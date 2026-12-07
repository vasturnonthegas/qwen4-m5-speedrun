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


def stream_completion(
    base_url: str,
    prompt: str,
    max_tokens: int,
    mode: str = "completions",
    user_msg: str | None = None,
    model_name: str = "qwen4",
    timeout: float = 240.0,
) -> dict[str, Any]:
    """Stream one greedy completion and measure exact TTFT, decode tok/s, e2e tok/s, and server timings."""
    if mode == "chat" and user_msg is not None:
        url = f"{base_url}/v1/chat/completions"
        payload = {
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

    return {
        "text": text,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": comp_tokens,
        "chunks": chunks,
        "ttft_ms": round(ttft_s * 1000.0, 2),
        "total_s": round(total_s, 4),
        "wall_decode_tps": round(wall_decode_tps, 2),
        "server_decode_tps": round(server_decode_tps, 2),
        "decode_tps": round(server_decode_tps if server_decode_tps > 0 else wall_decode_tps, 2),
        "e2e_tps": round(e2e_tps, 2),
        "prompt_tps": round(server_prompt_tps, 2),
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


def run_suite(
    base_url: str,
    name: str,
    mode: str = "completions",
    skip_quality: bool = False,
    skip_ppl: bool = False,
    pid: int | None = None,
    notes: str = "",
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

    # Speed workloads
    speed_results = []
    for w in SPEED_WORKLOADS:
        print(f"[{name}] Speed workload: {w['id']} ({w['label']})...", flush=True)
        r = stream_completion(base_url, w["prompt"], w["max_tokens"], mode=mode)
        print(
            f"   -> {r['decode_tps']:.2f} tok/s (wall={r['wall_decode_tps']:.2f}, "
            f"pp={r['prompt_tps']:.1f} tok/s, ttft={r['ttft_ms']:.0f}ms, n={r['completion_tokens']})",
            flush=True,
        )
        speed_results.append(
            {
                "id": w["id"],
                "label": w["label"],
                "decode_tps": r["decode_tps"],
                "wall_decode_tps": r["wall_decode_tps"],
                "server_decode_tps": r["server_decode_tps"],
                "e2e_tps": r["e2e_tps"],
                "prompt_tps": r["prompt_tps"],
                "ttft_ms": r["ttft_ms"],
                "prompt_tokens": r["prompt_tokens"],
                "completion_tokens": r["completion_tokens"],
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
    rss_gb = get_process_rss_gb(pid)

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

    # PPL check
    ppl_summary: dict[str, Any] = {"skipped": True}
    if not skip_ppl:
        print(f"[{name}] Running 8-passage perplexity check...", flush=True)
        ppl_summary = compute_ppl_llama(base_url, PPL_PASSAGES)
        print(f"   -> PPL: {ppl_summary.get('ppl')} (tokens={ppl_summary.get('tokens')})", flush=True)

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
            "rss_gb": rss_gb,
            "quality_passed": quality_summary.get("passed"),
            "quality_total": quality_summary.get("total"),
            "ppl": ppl_summary.get("ppl"),
            "baseline_char_match_pct": agreement.get("char_match_pct"),
        },
        "baseline_agreement": agreement,
        "speed": speed_results,
        "quality": quality_summary,
        "ppl": ppl_summary,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"{name}.json"
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"\n[{name}] SUMMARY: avg_decode={avg_decode} tok/s | short_avg={short_decode} tok/s | "
          f"long_pp={long_pp} tok/s | quality={quality_summary.get('passed')}/{quality_summary.get('total')} | "
          f"ppl={ppl_summary.get('ppl')} | rss={rss_gb} GB", flush=True)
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
    ap.add_argument("--notes", default="")
    ap.add_argument("--log-file", default="")
    args = ap.parse_args()

    if args.url:
        run_suite(args.url.rstrip("/"), args.name, mode=args.mode, skip_quality=args.skip_quality,
                  skip_ppl=args.skip_ppl, notes=args.notes)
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
            )
            res["load_time_s"] = round(load_s, 2)
            (RESULTS_DIR / f"{args.name}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
        finally:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=10)
            except Exception:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    pass
            log_f.close()
            time.sleep(1.5)


if __name__ == "__main__":
    main()
