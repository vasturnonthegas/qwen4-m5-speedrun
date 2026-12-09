#!/usr/bin/env python3
"""End-to-end M5 Max verification & benchmark script for Q4: 2048-grid prefix cache, disk reload, tb256 parity, SSE, Anthropic shim, and lmr/lo."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

WORKTREE = Path(__file__).resolve().parents[1]
MODEL_PATH = "/Users/taj/.cache/huggingface/hub/models--vkhrystych--Qwen4-35B-A3B-M5-Speedrun/snapshots/ba5acde144264957250c071c111432b37c4c3bde"
PORT = 18180


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])

STOP_TOKEN_IDS = [248046, 248044]
THINK_END_ID = 248069
SENTENCE_ENDINGS = (".", "!", "?", "\n")


def derive_phase2_seed(seed: int) -> int:
    return (int(seed) * 6364136223846793005 + 1442695040888963407) & 0x7FFFFFFF


def rollback_to_sentence_end(token_ids: list[int], token_strs: list[str], *, min_keep_floor: int = 24) -> int:
    if len(token_ids) <= min_keep_floor:
        return len(token_ids)
    for idx in range(len(token_ids) - 1, min_keep_floor - 1, -1):
        if token_strs[idx].endswith(SENTENCE_ENDINGS):
            return idx + 1
    return len(token_ids)


def token_sha(tokens: list[int]) -> str:
    return hashlib.sha256(",".join(str(int(t)) for t in tokens).encode()).hexdigest()[:12]


def http_json(method: str, path: str, payload: dict[str, Any] | None = None, *, timeout: float = 300.0) -> tuple[int, dict[str, Any], float]:
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=timeout)
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    body = json.dumps(payload) if payload is not None else None
    conn.request(method, path, body=body, headers=headers)
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8")
    elapsed = time.perf_counter() - t0
    conn.close()
    return resp.status, json.loads(raw), elapsed


def stream_openai_sse(path: str, payload: dict[str, Any], *, timeout: float = 300.0) -> dict[str, Any]:
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=timeout)
    conn.request("POST", path, body=json.dumps({**payload, "stream": True}),
                 headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    assert resp.status == 200, f"HTTP {resp.status}: {resp.read().decode()}"
    first_chunk_t: float | None = None
    chunk_times: list[float] = []
    final_obj: dict[str, Any] = {}
    text_parts: list[str] = []
    while True:
        raw_line = resp.readline()
        if not raw_line:
            break
        line = raw_line.decode("utf-8").strip()
        if not line.startswith("data: "):
            continue
        data = line[6:]
        if data == "[DONE]":
            break
        now = time.perf_counter()
        obj = json.loads(data)
        choice = (obj.get("choices") or [{}])[0]
        delta = choice.get("delta") or {}
        content_piece = delta.get("content") or delta.get("reasoning_content") or choice.get("text") or ""
        if content_piece:
            if first_chunk_t is None:
                first_chunk_t = now
            chunk_times.append(now)
            text_parts.append(str(content_piece))
        if obj.get("usage") or obj.get("tensorfold") or choice.get("finish_reason"):
            final_obj = obj
    total_s = time.perf_counter() - t0
    conn.close()
    gaps_ms = [(b - a) * 1000.0 for a, b in zip(chunk_times, chunk_times[1:])]
    return {
        "ttft_s": (first_chunk_t - t0) if first_chunk_t else total_s,
        "total_s": total_s,
        "chunks": len(chunk_times),
        "p50_gap_ms": statistics.median(gaps_ms) if gaps_ms else 0.0,
        "p95_gap_ms": sorted(gaps_ms)[min(len(gaps_ms) - 1, int(len(gaps_ms) * 0.95))] if gaps_ms else 0.0,
        "final": final_obj,
        "text": "".join(text_parts),
    }


def stream_anthropic_sse(payload: dict[str, Any], *, timeout: float = 300.0) -> dict[str, Any]:
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=timeout)
    conn.request(
        "POST",
        "/v1/messages",
        body=json.dumps({**payload, "stream": True}),
        headers={"Content-Type": "application/json", "x-api-key": "tensorfold", "anthropic-version": "2023-06-01"},
    )
    resp = conn.getresponse()
    assert resp.status == 200, f"Anthropic HTTP {resp.status}: {resp.read().decode()}"
    events: list[tuple[str, dict[str, Any]]] = []
    cur_event = ""
    first_delta_t: float | None = None
    while True:
        raw_line = resp.readline()
        if not raw_line:
            break
        line = raw_line.decode("utf-8").strip()
        if line.startswith("event: "):
            cur_event = line[7:].strip()
        elif line.startswith("data: "):
            data = json.loads(line[6:])
            events.append((cur_event, data))
            if cur_event == "content_block_delta" and first_delta_t is None:
                first_delta_t = time.perf_counter()
    conn.close()
    return {
        "ttft_s": (first_delta_t - t0) if first_delta_t else (time.perf_counter() - t0),
        "events": events,
    }


def start_server(mode: str, snapshot_dir: Path, log_path: Path) -> subprocess.Popen[str]:
    log_file = open(log_path, "w")
    cmd = [
        str(WORKTREE / "scripts" / "serve.sh"),
        "--mode", mode,
        "--model", MODEL_PATH,
        "--port", str(PORT),
        "--context", "16384",
        "--prefill-step", "2048",
        "--spill-gib", "4.0",
        "--snapshot-dir", str(snapshot_dir),
        "--alias", "qwen4",
        "--alias", "claude-sonnet-4-6",
    ]
    env = dict(os.environ)
    env["TENSORFOLD_PYTHON"] = "/Users/taj/projs/qwen4-m5-speedrun/.venv/bin/python"
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, text=True, env=env)
    proc._log_file = log_file  # type: ignore[attr-defined]
    deadline = time.perf_counter() + 240.0
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            log_file.flush()
            tail = log_path.read_text()[-4000:]
            raise RuntimeError(f"Server exited early (rc={proc.returncode}):\n{tail}")
        try:
            st, data, _ = http_json("GET", "/health", timeout=2.0)
            if st == 200 and data.get("status") == "ok":
                return proc
        except Exception:
            pass
        time.sleep(1.0)
    proc.terminate()
    raise TimeoutError("Timed out waiting for serve.sh /health")


def stop_server(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=45.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10.0)
    lf = getattr(proc, "_log_file", None)
    if lf is not None:
        lf.close()


def main() -> int:
    global PORT
    PORT = pick_free_port()
    tmpdir = Path(tempfile.mkdtemp(prefix="q4-verify-"))
    snap_dir = tmpdir / "snapshots"
    results: dict[str, Any] = {"model_path": MODEL_PATH, "port": PORT}
    try:
        # Prepare tokenizer locally (CPU) for crafting exact prompts
        sys.path.insert(0, str(WORKTREE / "engine"))
        from tensorfold.families.tokenizer import load_tokenizer

        tok = load_tokenizer(Path(MODEL_PATH))

        # 1. Build realistic ~4,600-token coding-agent prompt (2,230+ tok system, ~2,370 tok repo context)
        sys_prompt = (
            "You are a systems performance engineer auditing MLX Metal 4 kernels, GDN DeltaNet recurrence state, "
            "sparse block attention caching, and speculative MTP verification on Apple M5 Max.\n"
            + "\n".join(
                f"Invariant #{i}: State snapshots on the 2048-token grid preserve GatedDeltaNet ssm [1,32,128,128], "
                f"conv1d tail [1,3,8192], PLE 3-gram conv tail, and SparseAttention 4-token pooled indexer keys bit-for-bit."
                for i in range(32)
            )
        )
        repo_context = "\n".join(
            f"def kernel_block_{i}(x, k, v):\n    # Tile size 32x32 MMA tensor_ops pass over 2048-token sparse window {i}\n    return (x @ k.T) * v"
            for i in range(44)
        )
        user_q = (
            f"Review this kernel snippet:\n```python\n{repo_context}\n```\n\n"
            "Summarize 3 critical invariants for prefix snapshot parity in concise numbered bullets."
        )
        chat_payload = {
            "model": "qwen4",
            "messages": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_q}],
            "temperature": 0.0,
            "max_tokens": 96,
            "chat_template_kwargs": {"enable_thinking": False},
        }

        # 2. Build > 2,200-token tb256 raw token-ID prompt with open <think> header
        tb_doc = "\n".join(
            f"Section {i}: In multi-phase RL rollout decoding under a 256-token thinking budget, "
            "Phase 1 explores chain-of-thought reasoning up to 258 tokens before rolling back to the last complete sentence boundary, "
            "injecting token 248069 (</think>) with loss_mask=0, and continuing Phase 2 with deterministic derived seed."
            for i in range(34)
        )
        tb_messages = [
            {"role": "system", "content": "Solve problems carefully and step-by-step."},
            {"role": "user", "content": f"Reference manual:\n{tb_doc}\n\nProblem: Derive step by step why a prefix snapshot aligned at 2048 tokens eliminates O(N) prefill latency on Phase 2 and verify all parity bounds cleanly, then write a concise final verdict."},
        ]
        tb_raw = tok.apply_chat_template(
            tb_messages, tokenize=True, add_generation_prompt=True, enable_thinking=True, reasoning_effort="low"
        )
        tb_prompt_ids = [int(t) for t in (tb_raw["input_ids"] if hasattr(tb_raw, "keys") else tb_raw)]
        assert tb_prompt_ids[-1] == 248068 or tb_prompt_ids[-2:] == [248068, 198], f"Unexpected think opener tail: {tb_prompt_ids[-6:]}"
        assert len(tb_prompt_ids) > 2150, f"Expected > 2150 tokens, got {len(tb_prompt_ids)}"

        # ================= SERVER 1: Mode B (sweet-spot) =================
        print("==> Starting Server 1 (Mode B sweet-spot, 2048-grid)...", flush=True)
        proc1 = start_server("sweet-spot", snap_dir, tmpdir / "serve1.log")
        try:
            # --- Benchmark A: Cold vs Warm Repeated-Prefix (4.6K prompt) + Persistent Snapshot Creation ---
            cold_sse = stream_openai_sse("/v1/chat/completions", chat_payload)
            cold_rt = cold_sse["final"]["tensorfold"]
            cold_usage = cold_sse["final"]["usage"]
            cold_sha = cold_rt["token_sha"]
            assert cold_usage["prompt_tokens_details"]["cached_tokens"] == 0

            warm_sse = stream_openai_sse("/v1/chat/completions", chat_payload)
            warm_rt = warm_sse["final"]["tensorfold"]
            warm_usage = warm_sse["final"]["usage"]
            assert warm_usage["prompt_tokens_details"]["cached_tokens"] > 0
            assert warm_rt["token_sha"] == cold_sha, f"Warm parity mismatch: {warm_rt['token_sha']} != {cold_sha}"

            # --- Benchmark B: Partial 2048-grid prefix reuse in user message (subagent RepoMap sharing) ---
            partial_prefix = "\n".join(
                f"module_{i}.py: export function handle_batch_{i}(tokens: list[int], offset: int) -> float"
                for i in range(185)
            )
            p_req_1 = {
                "model": "qwen4",
                "messages": [{"role": "user", "content": partial_prefix + "\n\nSubagent A: list 2 exported names."}],
                "temperature": 0.0,
                "max_tokens": 32,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            p_req_2 = {
                "model": "qwen4",
                "messages": [{"role": "user", "content": partial_prefix + "\n\nSubagent B: summarize module count."}],
                "temperature": 0.0,
                "max_tokens": 32,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            p1_sse = stream_openai_sse("/v1/chat/completions", p_req_1)
            p2_sse = stream_openai_sse("/v1/chat/completions", p_req_2)
            assert p2_sse["final"]["usage"]["prompt_tokens_details"]["cached_tokens"] >= 2048

            # --- Benchmark C: tb256 Phase 1 -> Rollback -> Phase 2 (Greedy + Stochastic, MTP vs Serial) ---
            def run_tb256_once(*, temperature: float, seed: int, draft: bool) -> dict[str, Any]:
                req1 = {
                    "model": "qwen4",
                    "prompt": tb_prompt_ids,
                    "max_tokens": 258,
                    "temperature": temperature,
                    **({"seed": seed} if temperature > 0 else {}),
                    "stop_token_ids": STOP_TOKEN_IDS,
                    "return_token_ids": True,
                    "logprobs": 1,
                    "draft": draft,
                }
                _, p1, t1 = http_json("POST", "/v1/completions", req1)
                c1 = p1["choices"][0]
                p1_ids = c1["token_ids"]
                p1_lps = c1["logprobs"]["token_logprobs"]
                p1_strs = c1["logprobs"]["tokens"]
                assert len(p1_ids) == len(p1_lps) == len(p1_strs)

                if c1["finish_reason"] == "length":
                    kept = rollback_to_sentence_end(p1_ids, p1_strs, min_keep_floor=24)
                    p1_kept = p1_ids[:kept]
                    p1_kept_lp = p1_lps[:kept]
                    p2_prompt = [*tb_prompt_ids, *p1_kept, THINK_END_ID]
                    req2 = {
                        "model": "qwen4",
                        "prompt_token_ids": p2_prompt,
                        "max_tokens": 128,
                        "temperature": temperature,
                        **({"seed": derive_phase2_seed(seed)} if temperature > 0 else {}),
                        "stop_token_ids": STOP_TOKEN_IDS,
                        "return_token_ids": True,
                        "logprobs": 1,
                        "draft": draft,
                    }
                    _, p2, t2 = http_json("POST", "/v1/completions", req2)
                    c2 = p2["choices"][0]
                    p2_ids = c2["token_ids"]
                    p2_lps = c2["logprobs"]["token_logprobs"]
                    assert len(p2_ids) == len(p2_lps)
                    gen_ids = [*p1_kept, THINK_END_ID, *p2_ids]
                    old_logprobs = [*p1_kept_lp, 0.0, *p2_lps]
                    loss_mask = [1] * len(p1_kept) + [0] + [1] * len(p2_ids)
                    phase_tag = [0] * (len(p1_kept) + 1) + [1] * len(p2_ids)
                    assert len(gen_ids) == len(old_logprobs) == len(loss_mask) == len(phase_tag)
                else:
                    p1_kept = p1_ids
                    p2_prompt = tb_prompt_ids
                    p2 = None
                    p2_ids, p2_lps, t2 = [], [], 0.0
                    gen_ids = p1_ids
                    old_logprobs = p1_lps
                    loss_mask = [1] * len(p1_ids)
                    phase_tag = [0] * len(p1_ids)

                return {
                    "prompt_len": len(tb_prompt_ids),
                    "p1_cached": p1["usage"]["prompt_tokens_details"]["cached_tokens"],
                    "p1_tokens": len(p1_ids),
                    "p1_kept": len(p1_kept),
                    "p1_ttft_s": p1["tensorfold"]["time_to_first_token"],
                    "p1_wall_s": t1,
                    "p1_sha": token_sha(p1_ids),
                    "p1_lps": p1_lps,
                    "p2_prompt": p2_prompt,
                    "p2_cached": p2["usage"]["prompt_tokens_details"]["cached_tokens"] if p2 else 0,
                    "p2_ttft_s": p2["tensorfold"]["time_to_first_token"] if p2 else 0.0,
                    "p2_wall_s": t2,
                    "p2_tokens": len(p2_ids),
                    "p2_tok_s": p2["tensorfold"]["tokens_per_second"] if p2 else 0.0,
                    "p2_sha": token_sha(p2_ids),
                    "p2_lps": p2_lps,
                    "gen_sha": token_sha(gen_ids),
                    "gen_ids": gen_ids,
                    "old_logprobs": old_logprobs,
                }

            tb_greedy_mtp = run_tb256_once(temperature=0.0, seed=0, draft=True)
            tb_greedy_ser = run_tb256_once(temperature=0.0, seed=0, draft=False)
            assert tb_greedy_mtp["p2_cached"] >= 2048
            assert tb_greedy_mtp["gen_sha"] == tb_greedy_ser["gen_sha"], (
                f"Greedy MTP vs Serial SHA mismatch: {tb_greedy_mtp['gen_sha']} vs {tb_greedy_ser['gen_sha']}"
            )
            greedy_max_dlp = max(abs(a - b) for a, b in zip(tb_greedy_mtp["old_logprobs"], tb_greedy_ser["old_logprobs"]))
            assert greedy_max_dlp <= 0.05, f"Greedy max |delta logp| too large: {greedy_max_dlp}"

            tb_stoch_mtp = run_tb256_once(temperature=0.2, seed=42, draft=True)
            tb_stoch_ser = run_tb256_once(temperature=0.2, seed=42, draft=False)
            assert tb_stoch_mtp["gen_sha"] == tb_stoch_ser["gen_sha"], (
                f"Stochastic MTP vs Serial SHA mismatch: {tb_stoch_mtp['gen_sha']} vs {tb_stoch_ser['gen_sha']}"
            )
            stoch_max_dlp = max(abs(a - b) for a, b in zip(tb_stoch_mtp["old_logprobs"], tb_stoch_ser["old_logprobs"]))
            assert stoch_max_dlp <= 0.05

            # --- Benchmark D: Custom mid-stream stop_token_ids check ---
            probe_seq = tb_greedy_mtp["gen_ids"]
            assert len(probe_seq) >= 12
            target_stop_tok = int(next((t for t in probe_seq[6:40] if t not in probe_seq[:6]), probe_seq[8]))
            _, stop_res, _ = http_json(
                "POST",
                "/v1/completions",
                {
                    "model": "qwen4",
                    "prompt": tb_prompt_ids,
                    "max_tokens": 64,
                    "temperature": 0.0,
                    "ignore_eos": True,
                    "stop_token_ids": [target_stop_tok],
                    "return_token_ids": True,
                    "logprobs": 1,
                },
            )
            sc = stop_res["choices"][0]
            assert sc["finish_reason"] == "stop"
            assert sc["stop_reason"] == target_stop_tok
            assert sc["token_ids"][-1] == target_stop_tok
            assert len(sc["token_ids"]) == len(sc["logprobs"]["token_logprobs"])

            # --- Benchmark E: Anthropic /v1/messages + count_tokens + cache_read_input_tokens ---
            anth_req = {
                "model": "claude-sonnet-4-6",
                "max_tokens": 128,
                "system": [{"type": "text", "text": "You are a concise tool-using coding assistant.\n" + ("Keep replies crisp. " * 120),
                            "cache_control": {"type": "ephemeral"}}],
                "tools": [{
                    "name": "read_file",
                    "description": "Read a file from disk",
                    "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
                    "cache_control": {"type": "ephemeral"},
                }],
                "messages": [{"role": "user", "content": [{"type": "text", "text": "Read src/main.rs using read_file."}]}],
                "thinking": {"type": "enabled", "budget_tokens": 128},
                "temperature": 0.0,
            }
            _, ct_res, _ = http_json("POST", "/v1/messages/count_tokens", anth_req)
            assert ct_res["input_tokens"] > 500
            a1 = stream_anthropic_sse(anth_req)
            ev_types = [n for n, _ in a1["events"]]
            assert ev_types[0] == "message_start" and ev_types[-2] == "message_delta" and ev_types[-1] == "message_stop"
            a1_delta = [p for n, p in a1["events"] if n == "message_delta"][-1]
            # Turn 2 with same long system + tools + thinking mode -> verify cache_read_input_tokens > 0
            anth_req2 = {**anth_req, "messages": [{"role": "user", "content": "Reply with OK."}]}
            _, a2, _ = http_json("POST", "/v1/messages", anth_req2)
            assert a2["usage"]["cache_read_input_tokens"] > 0

            # --- Benchmark F: Ollama /api/ps, /api/tags, /api/show, /api/chat (model-router / lo) ---
            _, ps_res, _ = http_json("GET", "/api/ps")
            _, tags_res, _ = http_json("GET", "/api/tags")
            assert "qwen4" in [m["name"] for m in ps_res["models"]]
            assert "qwen4" in [m["name"] for m in tags_res["models"]]
            _, oc_res, _ = http_json(
                "POST",
                "/api/chat",
                {"model": "qwen4", "messages": [{"role": "user", "content": "Reply with OK only."}],
                 "stream": False, "think": False, "options": {"num_predict": 16, "temperature": 0.0}},
            )
            assert oc_res["done"] is True and oc_res["eval_count"] >= 1

            # --- Benchmark G: Steady-state 256-tok streaming SSE throughput (Mode B) ---
            sse_bench = stream_openai_sse(
                "/v1/chat/completions",
                {
                    "model": "qwen4",
                    "messages": [{"role": "user", "content": "Write a comprehensive Python implementation of a B+ tree with insert, search, and node splitting cleanly formatted."}],
                    "temperature": 0.0,
                    "max_tokens": 256,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            _, health1, _ = http_json("GET", "/health")
        finally:
            stop_server(proc1)

        # Record session-snapshots saved by proc1 shutdown, then clear them so proc2 runs cold Phase 2 reference
        session_dir = tmpdir / "session-snapshots"
        session_snap_files = [
            {"name": p.name, "size_mib": round(p.stat().st_size / 1024**2, 1)}
            for p in sorted(session_dir.glob("*.safetensors"))
        ] if session_dir.is_dir() else []
        shutil.rmtree(session_dir, ignore_errors=True)

        # ================= SERVER 2: Persistent Disk Reload & Cold Phase 2 Reference =================
        print("==> Starting Server 2 (restart from disk snapshots, cold Phase 2 check)...", flush=True)
        proc2 = start_server("sweet-spot", snap_dir, tmpdir / "serve2.log")
        try:
            # 1. Cold Phase 2 reference (note: session-snapshots cleared, snap_dir only holds chat_payload system blocks)
            _, p2_cold_ref, t_p2_cold = http_json(
                "POST",
                "/v1/completions",
                {
                    "model": "qwen4",
                    "prompt_token_ids": tb_greedy_mtp["p2_prompt"],
                    "max_tokens": 128,
                    "temperature": 0.0,
                    "stop_token_ids": STOP_TOKEN_IDS,
                    "return_token_ids": True,
                    "logprobs": 1,
                    "draft": True,
                },
            )
            p2_cold_cached = p2_cold_ref["usage"]["prompt_tokens_details"]["cached_tokens"]
            assert p2_cold_cached == 0, f"Expected cold Phase 2 cached_tokens == 0, got {p2_cold_cached}"
            p2_cold_ids = p2_cold_ref["choices"][0]["token_ids"]
            p2_cold_lps = p2_cold_ref["choices"][0]["logprobs"]["token_logprobs"]
            p2_cold_sha = token_sha(p2_cold_ids)
            assert p2_cold_sha == tb_greedy_mtp["p2_sha"], (
                f"Cached vs Cold Phase 2 SHA mismatch: {tb_greedy_mtp['p2_sha']} vs {p2_cold_sha}"
            )
            p2_cache_vs_cold_dlp = max(abs(a - b) for a, b in zip(tb_greedy_mtp["p2_lps"], p2_cold_lps))
            assert p2_cache_vs_cold_dlp <= 0.05

            # 2. Persistent Disk Snapshot Reload on chat_payload (first call after fresh server restart!)
            reloaded_sse = stream_openai_sse("/v1/chat/completions", chat_payload)
            reloaded_rt = reloaded_sse["final"]["tensorfold"]
            reloaded_usage = reloaded_sse["final"]["usage"]
            assert reloaded_usage["prompt_tokens_details"]["cached_tokens"] >= 2048
            assert reloaded_rt["token_sha"] == cold_sha, (
                f"Disk-reloaded parity mismatch: {reloaded_rt['token_sha']} != {cold_sha}"
            )
        finally:
            stop_server(proc2)

        # ================= SERVER 3: Quick Mode C (turbo, top_k=6) Peak SSE Throughput =================
        print("==> Starting Server 3 (Mode C turbo SSE throughput check)...", flush=True)
        proc3 = start_server("turbo", tmpdir / "snaps3", tmpdir / "serve3.log")
        try:
            turbo_sse = stream_openai_sse(
                "/v1/chat/completions",
                {
                    "model": "qwen4",
                    "messages": [{"role": "user", "content": "Write a comprehensive Python implementation of a B+ tree with insert, search, and node splitting cleanly formatted."}],
                    "temperature": 0.0,
                    "max_tokens": 256,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            _, health3, _ = http_json("GET", "/health")
        finally:
            stop_server(proc3)

        snap_files = [
            {"name": p.name, "size_mib": round(p.stat().st_size / 1024**2, 1)}
            for p in sorted(snap_dir.glob("*.safetensors"))
        ]

        results.update({
            "prefix_4k_cold": {
                "prompt_tokens": cold_usage["prompt_tokens"],
                "cached_tokens": cold_usage["prompt_tokens_details"]["cached_tokens"],
                "ttft_s": round(cold_sse["ttft_s"], 3),
                "engine_ttft_s": round(cold_rt["time_to_first_token"], 3),
                "prefill_s": round(cold_rt["prefill_seconds"], 3),
                "tok_s": round(cold_rt["tokens_per_second"], 1),
                "sha": cold_sha,
            },
            "prefix_4k_warm": {
                "prompt_tokens": warm_usage["prompt_tokens"],
                "cached_tokens": warm_usage["prompt_tokens_details"]["cached_tokens"],
                "ttft_s": round(warm_sse["ttft_s"], 3),
                "engine_ttft_s": round(warm_rt["time_to_first_token"], 3),
                "prefill_s": round(warm_rt["prefill_seconds"], 3),
                "tok_s": round(warm_rt["tokens_per_second"], 1),
                "sha": warm_rt["token_sha"],
                "ttft_speedup_x": round(cold_sse["ttft_s"] / max(warm_sse["ttft_s"], 1e-6), 1),
            },
            "prefix_4k_disk_reloaded": {
                "prompt_tokens": reloaded_usage["prompt_tokens"],
                "cached_tokens": reloaded_usage["prompt_tokens_details"]["cached_tokens"],
                "ttft_s": round(reloaded_sse["ttft_s"], 3),
                "engine_ttft_s": round(reloaded_rt["time_to_first_token"], 3),
                "prefill_s": round(reloaded_rt["prefill_seconds"], 3),
                "sha": reloaded_rt["token_sha"],
                "ttft_speedup_x": round(cold_sse["ttft_s"] / max(reloaded_sse["ttft_s"], 1e-6), 1),
                "saved_snapshots": snap_files,
                "saved_session_snapshots": session_snap_files,
            },
            "partial_2048_grid_user_prefix": {
                "p1_prompt_tokens": p1_sse["final"]["usage"]["prompt_tokens"],
                "p1_cached": p1_sse["final"]["usage"]["prompt_tokens_details"]["cached_tokens"],
                "p1_ttft_s": round(p1_sse["ttft_s"], 3),
                "p2_prompt_tokens": p2_sse["final"]["usage"]["prompt_tokens"],
                "p2_cached": p2_sse["final"]["usage"]["prompt_tokens_details"]["cached_tokens"],
                "p2_ttft_s": round(p2_sse["ttft_s"], 3),
                "ttft_speedup_x": round(p1_sse["ttft_s"] / max(p2_sse["ttft_s"], 1e-6), 1),
            },
            "tb256_parity": {
                "prompt_len": tb_greedy_mtp["prompt_len"],
                "p1_tokens": tb_greedy_mtp["p1_tokens"],
                "p1_kept": tb_greedy_mtp["p1_kept"],
                "p1_ttft_s": round(tb_greedy_mtp["p1_ttft_s"], 3),
                "p2_cached_tokens": tb_greedy_mtp["p2_cached"],
                "p2_cached_ttft_s": round(tb_greedy_mtp["p2_ttft_s"], 3),
                "p2_cold_cached_tokens": p2_cold_cached,
                "p2_cold_ttft_s": round(p2_cold_ref["tensorfold"]["time_to_first_token"], 3),
                "p2_ttft_speedup_x": round(p2_cold_ref["tensorfold"]["time_to_first_token"] / max(tb_greedy_mtp["p2_ttft_s"], 1e-6), 1),
                "greedy_mtp_sha": tb_greedy_mtp["gen_sha"],
                "greedy_serial_sha": tb_greedy_ser["gen_sha"],
                "greedy_max_abs_delta_logp": round(greedy_max_dlp, 6),
                "stoch_mtp_sha": tb_stoch_mtp["gen_sha"],
                "stoch_serial_sha": tb_stoch_ser["gen_sha"],
                "stoch_max_abs_delta_logp": round(stoch_max_dlp, 6),
                "p2_cached_sha": tb_greedy_mtp["p2_sha"],
                "p2_cold_sha": p2_cold_sha,
                "p2_cached_vs_cold_max_abs_delta_logp": round(p2_cache_vs_cold_dlp, 6),
                "stop_token_id_verified": target_stop_tok,
            },
            "anthropic_messages": {
                "count_tokens": ct_res["input_tokens"],
                "turn1_ttft_s": round(a1["ttft_s"], 3),
                "turn1_stop_reason": a1_delta["delta"]["stop_reason"],
                "turn2_input_tokens": a2["usage"]["input_tokens"],
                "turn2_cache_read_input_tokens": a2["usage"]["cache_read_input_tokens"],
            },
            "ollama_router_endpoints": {
                "ps_models": [m["name"] for m in ps_res["models"]],
                "tags_models": [m["name"] for m in tags_res["models"]],
                "chat_done": oc_res["done"],
                "chat_eval_count": oc_res["eval_count"],
            },
            "mode_b_sse_256": {
                "completion_tokens": sse_bench["final"]["usage"]["completion_tokens"],
                "decode_tok_s": round(sse_bench["final"]["tensorfold"]["tokens_per_second"], 1),
                "ttft_s": round(sse_bench["ttft_s"], 3),
                "chunks": sse_bench["chunks"],
                "p50_gap_ms": round(sse_bench["p50_gap_ms"], 2),
                "p95_gap_ms": round(sse_bench["p95_gap_ms"], 2),
                "acceptance_rate": round(sse_bench["final"]["speculative"]["acceptance_rate"], 3),
                "tokens_per_round": round(sse_bench["final"]["speculative"]["tokens_per_round"], 2),
                "memory_active_gib": round(health1["memory"]["active"] / 1024**3, 2),
                "memory_peak_gib": round(health1["memory"]["peak"] / 1024**3, 2),
                "memory_footprint_gib": round((health1["memory"].get("footprint") or 0) / 1024**3, 2),
                "memory_budget_gib": round(health1["memory"]["budget"] / 1024**3, 2),
            },
            "mode_c_sse_256": {
                "completion_tokens": turbo_sse["final"]["usage"]["completion_tokens"],
                "decode_tok_s": round(turbo_sse["final"]["tensorfold"]["tokens_per_second"], 1),
                "ttft_s": round(turbo_sse["ttft_s"], 3),
                "acceptance_rate": round(turbo_sse["final"]["speculative"]["acceptance_rate"], 3),
                "tokens_per_round": round(turbo_sse["final"]["speculative"]["tokens_per_round"], 2),
                "memory_peak_gib": round(health3["memory"]["peak"] / 1024**3, 2),
                "memory_footprint_gib": round((health3["memory"].get("footprint") or 0) / 1024**3, 2),
            },
        })
        print(json.dumps(results, indent=2), flush=True)
        out_json = WORKTREE / "bench" / "q4_verify_results.json"
        out_json.write_text(json.dumps(results, indent=2) + "\n")
        return 0
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
