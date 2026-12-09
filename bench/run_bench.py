#!/usr/bin/env python3
"""Universal benchmark & quality verification runner for Qwen4-35B-A3B speedrun.

Supports:
  1. Connecting to an already-running OpenAI-compatible server (--url)
  2. Launching a server command under the exclusive GPU lock (--cmd ...), waiting for /health,
     running warmup + 4 speed workloads + 16 quality tasks + optional 8-passage PPL check,
     tearing down cleanly, and saving structured JSON results.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import signal
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_suite import PPL_PASSAGES, QUALITY_TASKS, SPEED_WORKLOADS, chatml
from gpu_lock import gpu_lock, kill_port

RESULTS_DIR = Path(os.environ.get("QWEN4_RESULTS_DIR", str(Path(__file__).resolve().parent.parent / "results")))
STOP_TOKENS = ["<|im_end|>", "<|endoftext|>"]


def http_json(url: str, payload: dict | None = None, timeout: float = 180.0) -> Any:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_healthy(base_url: str, proc: subprocess.Popen | None, timeout: float = 240.0) -> float:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"Server exited early with rc={proc.returncode}")
        for ep in ("/health", "/v1/models"):
            try:
                req = urllib.request.Request(base_url + ep)
                with urllib.request.urlopen(req, timeout=3.0) as resp:
                    body = resp.read().decode("utf-8", errors="replace")
                    if resp.status == 200:
                        if '"warming": true' in body or '"status":"loading' in body:
                            continue
                        return time.monotonic() - t0
            except Exception:
                pass
        time.sleep(0.4)
    raise TimeoutError(f"Server at {base_url} not healthy after {timeout}s")


def get_metal_memory(base_url: str, reset_peak: bool = False) -> dict[str, Any]:
    """Fetch Metal active/cache/peak memory snapshot from TensorFold's /health endpoint."""
    qs = "?reset_peak=1" if reset_peak else ""
    try:
        health = http_json(f"{base_url}/health{qs}", timeout=15.0)
    except Exception:
        return {}
    mem = health.get("memory") or {}
    if not mem:
        return {}
    out: dict[str, Any] = {
        "active_bytes": int(mem.get("active", 0) or 0),
        "cache_bytes": int(mem.get("cache", 0) or 0),
        "peak_bytes": int(mem.get("peak", 0) or 0),
    }
    for k in ("active", "cache", "peak"):
        b = out[f"{k}_bytes"]
        out[f"{k}_gib"] = round(b / (1024**3), 3)
        out[f"{k}_gb"] = round(b / 1e9, 3)
    return out


def stream_completion(
    base_url: str,
    prompt: str,
    max_tokens: int,
    mode: str = "completions",
    user_msg: str | None = None,
    model_name: str = "qwen4",
    timeout: float = 240.0,
    draft: bool | None = None,
) -> dict[str, Any]:
    """Stream one greedy completion and measure exact TTFT, decode tok/s, e2e tok/s, and server timings."""
    if mode == "chat" and user_msg is not None:
        url = f"{base_url}/v1/chat/completions"
        payload: dict[str, Any] = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": "You are a helpful, concise, and accurate assistant."},
                {"role": "user", "content": user_msg},
            ],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "seed": 42,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
        }
    else:
        url = f"{base_url}/v1/completions"
        payload = {
            "model": model_name,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "seed": 42,
            "stop": STOP_TOKENS,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    if draft is False:
        payload["draft"] = False

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t_start = time.perf_counter()
    t_first: float | None = None
    t_last: float | None = None
    chunks = 0
    text_parts: list[str] = []
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    tf_runtime: dict[str, Any] = {}
    speculative: dict[str, Any] = {}

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                ev = json.loads(body)
            except json.JSONDecodeError:
                continue
            if "usage" in ev and ev["usage"]:
                usage = ev["usage"]
            if "timings" in ev and ev["timings"]:
                timings = ev["timings"]
            if "tensorfold" in ev and isinstance(ev["tensorfold"], dict):
                tf_runtime = ev["tensorfold"]
            if "speculative" in ev and isinstance(ev["speculative"], dict):
                speculative = ev["speculative"]
            choices = ev.get("choices") or []
            if choices:
                c0 = choices[0]
                piece = ""
                if "text" in c0 and c0["text"]:
                    piece = c0["text"]
                elif "delta" in c0 and isinstance(c0["delta"], dict):
                    piece = c0["delta"].get("content") or c0["delta"].get("reasoning_content") or ""
                if piece:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    t_last = now
                    chunks += 1
                    text_parts.append(piece)

    t_end = time.perf_counter()
    text = "".join(text_parts)
    comp_tokens = int(usage.get("completion_tokens") or timings.get("predicted_n") or chunks)
    prompt_tokens = int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0)
    cached_tokens = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    ttft_s = (t_first - t_start) if t_first is not None else (t_end - t_start)
    decode_s = max((t_last - t_first) if (t_first and t_last and t_last > t_first) else (t_end - t_start), 1e-6)
    total_s = max(t_end - t_start, 1e-6)

    # Prefer server-reported predicted_per_second if present; also compute wall-clock decode tok/s
    wall_decode_tps = max(comp_tokens - 1, 1) / decode_s if comp_tokens > 1 else comp_tokens / total_s
    e2e_tps = comp_tokens / total_s
    server_decode_tps = float(timings.get("predicted_per_second") or 0.0)
    server_prompt_tps = float(timings.get("prompt_per_second") or 0.0)
    if server_prompt_tps == 0.0 and prompt_tokens > 0 and ttft_s > 0:
        server_prompt_tps = prompt_tokens / ttft_s

    tf_tps = float(tf_runtime.get("tokens_per_second") or 0.0)
    tf_prefill_s = tf_runtime.get("prefill_seconds")

    return {
        "text": text,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": comp_tokens,
        "chunks": chunks,
        "ttft_ms": round(ttft_s * 1000.0, 2),
        "total_s": round(total_s, 4),
        "wall_decode_tps": round(wall_decode_tps, 2),
        "server_decode_tps": round(server_decode_tps, 2),
        "tf_server_decode_tps": round(tf_tps, 2) if tf_tps > 0 else 0.0,
        "tf_prefill_s": round(float(tf_prefill_s), 4) if tf_prefill_s is not None else None,
        "decode_tps": round(server_decode_tps if server_decode_tps > 0 else wall_decode_tps, 2),
        "e2e_tps": round(e2e_tps, 2),
        "prompt_tps": round(server_prompt_tps, 2),
        "token_sha": tf_runtime.get("token_sha"),
        "speculative": speculative,
        "timings": timings,
    }


def compute_ppl_llama(base_url: str, passages: list[str]) -> dict[str, Any]:
    """Compute generation logprob NLL across calibration continuations (works on OpenAI /v1/completions)."""
    total_nll = 0.0
    total_tokens = 0
    per_passage = []
    for idx, text in enumerate(passages):
        try:
            res = http_json(
                f"{base_url}/v1/completions",
                {
                    "model": "qwen4",
                    "prompt": text,
                    "max_tokens": 24,
                    "temperature": 0.0,
                    "seed": 42,
                    "logprobs": 1,
                },
                timeout=120.0,
            )
            lp = res["choices"][0].get("logprobs") or {}
            content = lp.get("content") or []
            valid = [float(x["logprob"]) for x in content if isinstance(x, dict) and x.get("logprob") is not None]
            if not valid:
                token_lps = lp.get("token_logprobs") or []
                valid = [float(x) for x in token_lps if x is not None and math.isfinite(float(x))]
            if valid:
                nll = -sum(valid)
                total_nll += nll
                total_tokens += len(valid)
                per_passage.append({"id": idx, "tokens": len(valid), "ppl": round(math.exp(nll / len(valid)), 4)})
        except Exception:
            pass
    if total_tokens == 0:
        return {"supported": False, "ppl": None, "tokens": 0}
    return {
        "supported": True,
        "ppl": round(math.exp(total_nll / total_tokens), 4),
        "avg_nll": round(total_nll / total_tokens, 6),
        "tokens": total_tokens,
        "passages": per_passage,
    }


def compute_baseline_agreement(speed_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare greedy outputs against baseline_01_nvme_default.json."""
    base_path = RESULTS_DIR / "baseline_01_nvme_default.json"
    if not base_path.exists():
        return {"available": False}
    try:
        base = json.loads(base_path.read_text())
        base_texts = {x["id"]: x.get("full_text", "") for x in base.get("speed", [])}
        exact_chars = 0
        total_chars = 0
        prefix_matches = {}
        for item in speed_results:
            wid = item["id"]
            bt = base_texts.get(wid, "")
            ct = item.get("full_text", "")
            if not bt:
                continue
            n = min(len(bt), len(ct))
            same = sum(1 for a, b in zip(bt, ct) if a == b)
            lcp = 0
            while lcp < n and bt[lcp] == ct[lcp]:
                lcp += 1
            exact_chars += same
            total_chars += max(len(bt), len(ct), 1)
            prefix_matches[wid] = {"lcp_chars": lcp, "base_len": len(bt), "cur_len": len(ct), "exact": bt == ct}
        if total_chars == 0:
            return {"available": False}
        return {
            "available": True,
            "char_match_pct": round(100.0 * exact_chars / total_chars, 2),
            "workloads": prefix_matches,
        }
    except Exception:
        return {"available": False}


def get_process_rss_gb(pid: int | None) -> float:
    if pid is None:
        return 0.0
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
        return round(int(out) / (1024 * 1024), 2)
    except Exception:
        return 0.0


def run_parity_check(base_url: str, mode: str = "completions") -> dict[str, Any]:
    """Verify 100% greedy token_sha and text parity between speculative (draft=True) and serial (draft=False)."""
    nonce = int(time.time())
    probes = [
        ("parity_code", chatml(f"[ref:{nonce}] Write a Python function `is_prime(n: int) -> bool` using trial division up to isqrt(n)."), 96),
        ("parity_math", chatml(f"[ref:{nonce}] Solve step by step: 19 * 27 + 144 / 12. End with ANSWER: <number>."), 96),
        ("parity_fact", chatml(f"[ref:{nonce}] What is the atomic number of Tungsten and what year was the Treaty of Westphalia signed?"), 96),
    ]
    cases = []
    exact_matches = 0
    for pid, prompt, max_toks in probes:
        spec_r = stream_completion(base_url, prompt, max_toks, mode=mode, draft=True)
        serial_r = stream_completion(base_url, prompt, max_toks, mode=mode, draft=False)
        text_eq = spec_r["text"] == serial_r["text"]
        sha_eq = (
            spec_r.get("token_sha") is not None
            and spec_r.get("token_sha") == serial_r.get("token_sha")
        )
        ok = bool(text_eq and (sha_eq or spec_r.get("token_sha") is None))
        exact_matches += int(ok)
        cases.append({
            "id": pid,
            "passed": ok,
            "text_equal": text_eq,
            "sha_equal": sha_eq,
            "spec_sha": spec_r.get("token_sha"),
            "serial_sha": serial_r.get("token_sha"),
            "spec_tokens": spec_r["completion_tokens"],
            "serial_tokens": serial_r["completion_tokens"],
            "spec_decode_tps": spec_r["decode_tps"],
            "serial_decode_tps": serial_r["decode_tps"],
        })
    return {
        "passed": exact_matches,
        "total": len(cases),
        "all_exact": exact_matches == len(cases),
        "cases": cases,
    }


def run_suite(
    base_url: str,
    name: str,
    mode: str = "completions",
    skip_quality: bool = False,
    skip_ppl: bool = False,
    pid: int | None = None,
    notes: str = "",
    parity_check: bool = False,
) -> dict[str, Any]:
    # Warmup
    print(f"[{name}] Running warmup...", flush=True)
    _ = stream_completion(
        base_url,
        chatml("Say hello in one sentence."),
        max_tokens=32,
        mode=mode,
        user_msg="Say hello in one sentence.",
    )
    metal_post_warmup = get_metal_memory(base_url, reset_peak=True)

    # Speed workloads
    speed_results = []
    for w in SPEED_WORKLOADS:
        print(f"[{name}] Speed workload: {w['id']} ({w['label']})...", flush=True)
        r = stream_completion(base_url, w["prompt"], w["max_tokens"], mode=mode)
        spec = r.get("speculative") or {}
        tpr = spec.get("tokens_per_round")
        spec_str = f", tpr={tpr:.2f}" if isinstance(tpr, (int, float)) else ""
        print(
            f"   -> {r['decode_tps']:.2f} tok/s (wall={r['wall_decode_tps']:.2f}, "
            f"tf_srv={r['tf_server_decode_tps']:.2f}, pp={r['prompt_tps']:.1f} tok/s, "
            f"ttft={r['ttft_ms']:.0f}ms, cached={r['cached_tokens']}, n={r['completion_tokens']}{spec_str})",
            flush=True,
        )
        speed_results.append(
            {
                "id": w["id"],
                "label": w["label"],
                "decode_tps": r["decode_tps"],
                "wall_decode_tps": r["wall_decode_tps"],
                "server_decode_tps": r["server_decode_tps"],
                "tf_server_decode_tps": r["tf_server_decode_tps"],
                "tf_prefill_s": r["tf_prefill_s"],
                "e2e_tps": r["e2e_tps"],
                "prompt_tps": r["prompt_tps"],
                "ttft_ms": r["ttft_ms"],
                "prompt_tokens": r["prompt_tokens"],
                "cached_tokens": r["cached_tokens"],
                "completion_tokens": r["completion_tokens"],
                "token_sha": r["token_sha"],
                "speculative": spec,
                "timings": r["timings"],
                "sample_prefix": r["text"][:200],
                "full_text": r["text"],
            }
        )

    agreement = compute_baseline_agreement(speed_results) if name != "baseline_01_nvme_default" else {"available": False}

    avg_decode = round(statistics.mean(x["decode_tps"] for x in speed_results), 2)
    avg_wall_decode = round(statistics.mean(x["wall_decode_tps"] for x in speed_results), 2)
    avg_e2e = round(statistics.mean(x["e2e_tps"] for x in speed_results), 2)
    short_decode = round(statistics.mean(x["decode_tps"] for x in speed_results[:3]), 2)
    long_pp = speed_results[-1]["prompt_tps"]
    long_ttft_ms = speed_results[-1]["ttft_ms"]
    short_avg_ttft_ms = round(statistics.mean(x["ttft_ms"] for x in speed_results[:3]), 2)
    rss_gb = get_process_rss_gb(pid)

    spec_items = [x["speculative"] for x in speed_results if x.get("speculative")]
    total_rounds = sum(int(s.get("rounds", 0) or 0) for s in spec_items)
    total_drafted = sum(int(s.get("drafted", 0) or 0) for s in spec_items)
    total_accepted = sum(int(s.get("accepted", 0) or 0) for s in spec_items)
    total_spec_tokens = sum(int(x["completion_tokens"]) for x in speed_results if x.get("speculative"))
    avg_tokens_per_round = round(total_spec_tokens / total_rounds, 3) if total_rounds > 0 else None
    avg_acceptance_rate = round(total_accepted / total_drafted, 4) if total_drafted > 0 else None

    # Quality suite
    quality_summary: dict[str, Any] = {"skipped": True}
    if not skip_quality:
        print(f"[{name}] Running 16-task verifiable quality suite...", flush=True)
        q_items = []
        passed = 0
        by_cat: dict[str, list[bool]] = {}
        for task in QUALITY_TASKS:
            r = stream_completion(base_url, task["prompt"], task["max_tokens"], mode=mode)
            ok, msg = task["check"](r["text"])
            passed += int(ok)
            by_cat.setdefault(task["category"], []).append(ok)
            q_items.append(
                {
                    "id": task["id"],
                    "category": task["category"],
                    "passed": ok,
                    "detail": msg,
                    "tokens": r["completion_tokens"],
                    "decode_tps": r["decode_tps"],
                    "token_sha": r["token_sha"],
                    "speculative": r["speculative"],
                    "output_snippet": r["text"][:240],
                }
            )
            status = "PASS" if ok else f"FAIL ({msg})"
            print(f"   [{task['id']}] {status} ({r['decode_tps']:.1f} tok/s)", flush=True)
        quality_summary = {
            "skipped": False,
            "passed": passed,
            "total": len(QUALITY_TASKS),
            "accuracy": round(passed / len(QUALITY_TASKS), 4),
            "by_category": {k: f"{sum(v)}/{len(v)}" for k, v in by_cat.items()},
            "tasks": q_items,
        }

    metal_post_suite = get_metal_memory(base_url, reset_peak=False)

    # Optional speculative vs serial parity check
    parity_summary: dict[str, Any] = {"skipped": True}
    if parity_check:
        print(f"[{name}] Running speculative vs serial SHA parity check...", flush=True)
        parity_summary = {"skipped": False, **run_parity_check(base_url, mode=mode)}
        print(
            f"   -> Parity: {parity_summary['passed']}/{parity_summary['total']} exact SHA matches",
            flush=True,
        )

    # PPL check
    ppl_summary: dict[str, Any] = {"skipped": True}
    if not skip_ppl:
        print(f"[{name}] Running 8-passage perplexity check...", flush=True)
        ppl_summary = compute_ppl_llama(base_url, PPL_PASSAGES)
        print(f"   -> PPL: {ppl_summary.get('ppl')} (tokens={ppl_summary.get('tokens')})", flush=True)

    startup_peak_gib = metal_post_warmup.get("peak_gib", 0.0)
    suite_peak_gib = metal_post_suite.get("peak_gib", 0.0)
    peak_metal_gib = max(startup_peak_gib, suite_peak_gib) or None
    startup_peak_gb = metal_post_warmup.get("peak_gb", 0.0)
    suite_peak_gb = metal_post_suite.get("peak_gb", 0.0)
    peak_metal_gb = max(startup_peak_gb, suite_peak_gb) or None

    result = {
        "name": name,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "notes": notes,
        "summary": {
            "avg_decode_tps": avg_decode,
            "short_avg_decode_tps": short_decode,
            "avg_wall_decode_tps": avg_wall_decode,
            "avg_e2e_tps": avg_e2e,
            "long_ctx_prompt_tps": long_pp,
            "long_ctx_ttft_ms": long_ttft_ms,
            "short_avg_ttft_ms": short_avg_ttft_ms,
            "avg_tokens_per_round": avg_tokens_per_round,
            "avg_acceptance_rate": avg_acceptance_rate,
            "rss_gb": rss_gb,
            "active_metal_gib": metal_post_suite.get("active_gib"),
            "active_metal_gb": metal_post_suite.get("active_gb"),
            "suite_peak_metal_gib": suite_peak_gib or None,
            "suite_peak_metal_gb": suite_peak_gb or None,
            "peak_metal_gib": peak_metal_gib,
            "peak_metal_gb": peak_metal_gb,
            "quality_passed": quality_summary.get("passed"),
            "quality_total": quality_summary.get("total"),
            "ppl": ppl_summary.get("ppl"),
            "parity_passed": parity_summary.get("passed"),
            "parity_total": parity_summary.get("total"),
            "baseline_char_match_pct": agreement.get("char_match_pct"),
        },
        "metal_memory": {
            "post_warmup_startup_peak": metal_post_warmup,
            "post_suite": metal_post_suite,
        },
        "parity": parity_summary,
        "baseline_agreement": agreement,
        "speed": speed_results,
        "quality": quality_summary,
        "ppl": ppl_summary,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"{name}.json"
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"\n[{name}] SUMMARY: avg_decode={avg_decode} tok/s | short_avg={short_decode} tok/s | "
          f"long_pp={long_pp} tok/s | ttft_4k={long_ttft_ms}ms | tpr={avg_tokens_per_round} | "
          f"quality={quality_summary.get('passed')}/{quality_summary.get('total')} | "
          f"parity={parity_summary.get('passed')}/{parity_summary.get('total')} | "
          f"peak_metal={peak_metal_gib} GiB ({peak_metal_gb} GB) | ppl={ppl_summary.get('ppl')} | rss={rss_gb} GB",
          flush=True)
    print(f"[{name}] Saved -> {out_path}", flush=True)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="Experiment identifier")
    ap.add_argument("--url", help="Already-running server base URL")
    ap.add_argument("--cmd", help="Server launch command (run under GPU lock)")
    ap.add_argument("--port", type=int, default=18080, help="Port used when --cmd is provided")
    ap.add_argument("--mode", choices=["completions", "chat"], default="completions")
    ap.add_argument("--skip-quality", action="store_true")
    ap.add_argument("--skip-ppl", action="store_true")
    ap.add_argument("--parity-check", action="store_true", help="Verify greedy draft=True vs draft=False SHA parity")
    ap.add_argument("--notes", default="")
    ap.add_argument("--log-file", default="")
    args = ap.parse_args()

    if args.url:
        run_suite(args.url.rstrip("/"), args.name, mode=args.mode, skip_quality=args.skip_quality,
                  skip_ppl=args.skip_ppl, notes=args.notes, parity_check=args.parity_check)
        return

    if not args.cmd:
        ap.error("Provide either --url or --cmd")

    with gpu_lock(holder=args.name):
        kill_port(args.port)
        log_path = Path(args.log_file) if args.log_file else (RESULTS_DIR / f"{args.name}.server.log")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_f = open(log_path, "w")
        print(f"[{args.name}] Launching server: {args.cmd}", flush=True)
        proc = subprocess.Popen(
            args.cmd,
            shell=True,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            preexec_fn=os.setsid,
        )
        try:
            base_url = f"http://127.0.0.1:{args.port}"
            load_s = wait_healthy(base_url, proc, timeout=300.0)
            print(f"[{args.name}] Server healthy in {load_s:.1f}s (pid={proc.pid})", flush=True)
            res = run_suite(
                base_url,
                args.name,
                mode=args.mode,
                skip_quality=args.skip_quality,
                skip_ppl=args.skip_ppl,
                pid=proc.pid,
                notes=args.notes,
                parity_check=args.parity_check,
            )
            res["load_time_s"] = round(load_s, 2)
            (RESULTS_DIR / f"{args.name}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
        finally:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=15)
            except Exception:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    pass
            log_f.close()
            time.sleep(1.5)


if __name__ == "__main__":
    main()
