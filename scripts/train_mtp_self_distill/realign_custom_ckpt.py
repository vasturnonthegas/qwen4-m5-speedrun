#!/usr/bin/env python3
"""Re-align Flash Next `blk.40` (MTP head) in ~2 minutes on Apple M5 Max for any custom/post-trained Qwen4 checkpoint.

Supports:
  - Any Qwen4 MLX checkpoint layout (`model*.safetensors`, prefixed or unprefixed, gamma or gamma-1 norms)
  - Stripped-MTP checkpoints (auto-initializes `mtp.*` from a cached donor Qwen4 MTP checkpoint or `--donor-mtp`)
  - Post-trained PEFT/LoRA checkpoints (`--adapter adapters.safetensors` or adapter dir)
  - Custom domain prompts (`--prompts-jsonl path.jsonl`) or built-in disjoint coding/agentic/math/prose mix
  - Presets: `fast-2min` (default, ~90-120s), `full-v3`, `smoke`
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "200")
os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "100000")

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent

for p in (ROOT / "engine", ROOT / "bench", EXP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten
import numpy as np

from mtp_core import (
    TrainableFlashMTP,
    evaluate_fast_multistep,
    load_packed_split,
)
from prompts_bank import TRAIN_PROMPTS, VAL_PROMPTS, chatml
from step2_generate_dataset import (
    apply_lora_adapter_to_runtime,
    rollout_batched,
    save_split,
)
from train_mtp import clip_grad_norm, compute_seq_loss

PRESETS: dict[str, dict[str, Any]] = {
    "smoke": {
        "train_count": 8,
        "val_count": 4,
        "max_tokens": 48,
        "val_max_tokens": 48,
        "batch_seqs": 4,
        "rollout_batch": 8,
        "epochs": 1,
        "num_steps": 4,
        "step_weights": [4.0, 2.0, 1.2, 0.8],
        "kl_weight": 0.90,
        "ce_weight": 0.10,
        "lr": 3e-5,
        "min_lr": 1e-5,
        "weight_decay": 0.05,
        "use_ste": True,
    },
    "fast-2min": {
        "train_count": 64,
        "val_count": 12,
        "max_tokens": 80,
        "val_max_tokens": 96,
        "batch_seqs": 4,
        "rollout_batch": 8,
        "epochs": 4,
        "num_steps": 5,
        "step_weights": [5.0, 2.0, 1.2, 0.8, 0.5],
        "kl_weight": 0.90,
        "ce_weight": 0.10,
        "lr": 4e-5,
        "min_lr": 4e-6,
        "weight_decay": 0.05,
        "use_ste": True,
    },
    "full-v3": {
        "train_count": 128,
        "val_count": 12,
        "max_tokens": 128,
        "val_max_tokens": 144,
        "batch_seqs": 4,
        "rollout_batch": 8,
        "epochs": 8,
        "num_steps": 6,
        "step_weights": [5.5, 2.2, 1.4, 1.0, 0.7, 0.5],
        "kl_weight": 0.90,
        "ce_weight": 0.10,
        "lr": 3e-5,
        "min_lr": 2e-6,
        "weight_decay": 0.05,
        "use_ste": True,
    },
}

# Extra coding / JSON / tool-call prompts strictly disjoint from eval_suite & bench workloads
_AGENTIC_REALIGN_PROMPTS: list[tuple[str, str, str]] = [
    ("realign_tool_01", "structured",
     "You are calling an API tool. Output ONLY a <tool_call> block with JSON {\"name\": \"read_metrics\", \"arguments\": {\"service\": \"billing-api\", \"window_sec\": 300, \"quantiles\": [0.5, 0.95, 0.99]}}."),
    ("realign_tool_02", "structured",
     "Emit a unified git patch and a <tool_call> block invoking run_tests for module tests/test_parser.py after fixing an off-by-one slice end index."),
    ("realign_py_03", "code",
     "Write a Python dataclass PipelineConfig with frozen=True, slots=True, validation in __post_init__, and a to_dict/from_dict roundtrip."),
    ("realign_rust_04", "code",
     "Write a small Rust enum ParseError with Display + std::error::Error implementations and a helper fn parse_port(s: &str) -> Result<u16, ParseError>."),
    ("realign_json_05", "structured",
     "Return valid JSON for a Kubernetes Deployment manifest containing container image api-gateway:2.4.1, readinessProbe /healthz, and resource limits cpu=500m memory=512Mi."),
    ("realign_py_06", "code",
     "Refactor a Python function group_events_by_user(records) to use typing.TypedDict, collections.defaultdict, and deterministic sorted output."),
    ("realign_rust_07", "code",
     "Write a Rust trait StorageBackend with async-free get/put/delete methods returning Result<Option<Vec<u8>>, StorageError> and an in-memory BTreeMap implementation."),
    ("realign_tool_08", "structured",
     "You need to inspect src/router.rs lines 40..120 before patching. Respond ONLY with <tool_call>{\"name\":\"read_range\",\"arguments\":{\"path\":\"src/router.rs\",\"start\":40,\"end\":120}}</tool_call>."),
]


def _default_prompt_bank(preset_cfg: dict[str, Any], seed: int = 42) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train_n = int(preset_cfg["train_count"])
    val_n = int(preset_cfg["val_count"])
    max_t = int(preset_cfg["max_tokens"])
    val_t = int(preset_cfg["val_max_tokens"])

    agentic_specs = [
        {"id": pid, "category": cat, "max_tokens": max_t, "prompt": chatml(body)}
        for pid, cat, body in _AGENTIC_REALIGN_PROMPTS
    ]
    pool: list[dict[str, Any]] = []
    # Mix TRAIN_PROMPTS categories interleaved with agentic prompts (no single category dominates)
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for p in TRAIN_PROMPTS:
        by_cat.setdefault(p["category"], []).append({**p, "max_tokens": min(max_t, int(p.get("max_tokens", max_t)))})
    by_cat.setdefault("agentic", []).extend(agentic_specs)
    # Keep long_ctx bounded inside fast-2min so prefill stays crisp
    cat_order = ["code", "agentic", "structured", "math", "prose", "code", "structured", "prose"]
    idx_map = {k: 0 for k in by_cat}
    seen: set[str] = set()
    while len(pool) < train_n:
        progressed = False
        for c in cat_order:
            lst = by_cat.get(c, [])
            if idx_map[c] < len(lst):
                item = lst[idx_map[c]]
                idx_map[c] += 1
                if item["id"] not in seen:
                    seen.add(item["id"])
                    pool.append(item)
                    progressed = True
                    if len(pool) >= train_n:
                        break
        if not progressed:
            break
    if len(pool) < train_n:
        from prompts_bank_v3 import TRAIN_PROMPTS_V3_EXTRA

        rng = random.Random(seed)
        extras = [{**p, "max_tokens": min(max_t, int(p.get("max_tokens", max_t)))} for p in TRAIN_PROMPTS_V3_EXTRA]
        rng.shuffle(extras)
        for item in extras:
            if item["id"] not in seen:
                seen.add(item["id"])
                pool.append(item)
                if len(pool) >= train_n:
                    break

    vals = [
        {**v, "max_tokens": min(val_t, int(v.get("max_tokens", val_t)))}
        for v in VAL_PROMPTS[:val_n]
    ]
    return pool[:train_n], vals


def _load_prompts_jsonl(path: Path, tok: Any, default_max_tokens: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    specs: list[dict[str, Any]] = []
    for idx, line in enumerate(Path(path).read_text().splitlines()):
        s = line.strip()
        if not s:
            continue
        obj = json.loads(s)
        if "prompt" in obj:
            prompt_str = str(obj["prompt"])
        elif "messages" in obj:
            if hasattr(tok, "apply_chat_template"):
                prompt_str = tok.apply_chat_template(obj["messages"], tokenize=False, add_generation_prompt=True)
            else:
                last_user = next((m["content"] for m in reversed(obj["messages"]) if m.get("role") == "user"), "")
                prompt_str = chatml(str(last_user))
        else:
            raise ValueError(f"Line {idx + 1} in {path} must contain 'prompt' or 'messages'")
        specs.append({
            "id": str(obj.get("id", f"custom_{idx:04d}")),
            "category": str(obj.get("category", "custom")),
            "max_tokens": int(obj.get("max_tokens", default_max_tokens)),
            "prompt": prompt_str,
        })
    if len(specs) < 6:
        raise ValueError(f"Need at least 6 prompts in {path} to split train/val, got {len(specs)}")
    val_n = max(2, min(12, len(specs) // 6))
    return specs[:-val_n], specs[-val_n:]


def _collect_eos_ids(tok: Any) -> set[int]:
    eos_ids = {int(x) for x in (getattr(tok, "eos_token_ids", []) or [])}
    eos_one = getattr(tok, "eos_token_id", None)
    if eos_one is not None:
        eos_ids.add(int(eos_one))
    for stop_s in ("<|im_end|>", "<|endoftext|>"):
        ids = tok.encode(stop_s, add_special_tokens=False)
        if len(ids) == 1:
            eos_ids.add(int(ids[0]))
    return eos_ids


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Re-align Qwen4 Flash Next blk.40 (MTP head) on Apple M5 Max in ~2 minutes."
    )
    ap.add_argument("--model", required=True, help="Path to post-trained/quantized Qwen4 MLX checkpoint directory")
    ap.add_argument("--out", required=True, help="Output directory for checkpoint with re-aligned blk.40")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="fast-2min", help="Training schedule preset")
    ap.add_argument("--adapter", default=None, help="Optional MLX LoRA adapter directory or .safetensors to fuse")
    ap.add_argument("--donor-mtp", default=None, help="Optional donor Qwen4 checkpoint if --model stripped mtp.*")
    ap.add_argument("--prompts-jsonl", default=None, help="Optional JSONL prompt file overriding built-in mix")
    ap.add_argument("--work-dir", default=None, help="Optional scratch directory for dataset .npz artifacts")
    ap.add_argument("--keep-work", action="store_true", help="Keep intermediate train/val .npz files after completion")
    ap.add_argument("--epochs", type=int, default=None, help="Override preset epoch count")
    ap.add_argument("--num-steps", type=int, default=None, help="Override preset K speculative training depth")
    ap.add_argument("--max-train-seqs", type=int, default=None, help="Override preset train trajectory count")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_total0 = time.perf_counter()

    model_dir = Path(args.model).resolve()
    out_dir = Path(args.out).resolve()
    if not (model_dir / "config.json").is_file():
        raise FileNotFoundError(f"No config.json in --model {model_dir}")

    cfg = dict(PRESETS[args.preset])
    if args.epochs is not None:
        cfg["epochs"] = int(args.epochs)
    if args.num_steps is not None:
        cfg["num_steps"] = int(args.num_steps)
    if args.max_train_seqs is not None:
        cfg["train_count"] = int(args.max_train_seqs)
    num_steps = int(cfg["num_steps"])
    step_weights = list(cfg["step_weights"])[:num_steps]
    while len(step_weights) < num_steps:
        step_weights.append(step_weights[-1] * 0.75)

    work_dir = Path(args.work_dir).resolve() if args.work_dir else (out_dir.parent / f".{out_dir.name}_realign_tmp")
    work_dir.mkdir(parents=True, exist_ok=True)
    train_npz = work_dir / "train_split.npz"
    val_npz = work_dir / "val_split.npz"

    print(
        f"[q3-distill] model={model_dir} preset={args.preset} "
        f"train={cfg['train_count']} val={cfg['val_count']} epochs={cfg['epochs']} K={num_steps}",
        flush=True,
    )

    from tensorfold.families.qwen4_exp.runtime import load as load_runtime
    from tensorfold.server.memory_budget import PROCESS_BYTES, configure_mlx, memory_limit_bytes
    from tensorfold.server.residency import unwire, wire_resident

    # Phase 1: Teacher rollouts (base model + optional LoRA adapter)
    t_load0 = time.perf_counter()
    configure_mlx(mx, 2 * 1024**3)
    mem_lim = memory_limit_bytes(mx)
    runtime, tok = load_runtime(model_dir, drafts=0)
    adapter_fused = 0
    if args.adapter:
        adapter_fused = apply_lora_adapter_to_runtime(runtime, args.adapter)
        print(f"[q3-distill] Fused {adapter_fused} adapter weight tensors from {args.adapter}", flush=True)
    wired = wire_resident(mx, max(0, mem_lim - PROCESS_BYTES))
    load_s = time.perf_counter() - t_load0
    print(f"[q3-distill] Base model loaded in {load_s:.2f}s (wired={wired / 1e9:.2f} GB)", flush=True)

    if args.prompts_jsonl:
        train_specs, val_specs = _load_prompts_jsonl(Path(args.prompts_jsonl), tok, int(cfg["max_tokens"]))
    else:
        train_specs, val_specs = _default_prompt_bank(cfg, seed=args.seed)

    eos_ids = _collect_eos_ids(tok)
    t_roll0 = time.perf_counter()
    train_items = rollout_batched(
        runtime, tok, eos_ids, train_specs, batch_size=int(cfg["rollout_batch"]), log_prefix="train"
    )
    val_items = rollout_batched(
        runtime, tok, eos_ids, val_specs, batch_size=int(cfg["rollout_batch"]), log_prefix="val"
    )
    rollout_s = time.perf_counter() - t_roll0
    train_stats = save_split(train_npz, train_items)
    val_stats = save_split(val_npz, val_items)
    print(
        f"[q3-distill] Rollouts complete in {rollout_s:.2f}s | "
        f"train={train_stats['total_gen_tokens']} toks, val={val_stats['total_gen_tokens']} toks",
        flush=True,
    )

    # Free base model weights cleanly before MTP self-distillation
    unwire(mx)
    del runtime, tok, train_items, val_items
    gc.collect()
    mx.clear_cache()
    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()

    # Phase 2: Generic TrainableFlashMTP (~1.1 GB) Multi-Step STE Q4 Self-Distillation
    t_train0 = time.perf_counter()
    mx.random.seed(args.seed)
    rng = random.Random(args.seed)

    train_seqs = [
        s for s in load_packed_split(train_npz)
        if len(s["tokens"]) - max(0, int(s["prompt_len"]) - 1) >= num_steps + 2
    ]
    val_seqs = [
        s for s in load_packed_split(val_npz)
        if len(s["tokens"]) - max(0, int(s["prompt_len"]) - 1) >= num_steps + 2
    ]
    if not train_seqs or not val_seqs:
        raise RuntimeError(f"Insufficient valid sequences after filtering: train={len(train_seqs)} val={len(val_seqs)}")

    mtp = TrainableFlashMTP(
        model_dir,
        fc_mode="full",
        hc_mode="full",
        attn_mode="full",
        shared_mode="full",
        gate_trainable=True,
        norm_trainable=True,
        use_ste=bool(cfg["use_ste"]),
        donor_mtp_dir=Path(args.donor_mtp).resolve() if args.donor_mtp else None,
    )
    n_params = sum(p.size for _, p in tree_flatten(mtp.trainable_parameters()))
    resolved_info = mtp._resolved
    print(
        f"[q3-distill] TrainableFlashMTP ready ({n_params / 1e6:.2f}M params | "
        f"from_donor={resolved_info['from_donor']} norm_one={resolved_info['norm_around_one']})",
        flush=True,
    )

    val_base = evaluate_fast_multistep(mtp, val_seqs, max_k=num_steps, use_ste_eval=True)
    eval_key = f"K={num_steps}"
    base_score = float(val_base["E_acc"][eval_key])
    print(
        f"[q3-distill] Baseline VAL E_acc[{eval_key}]={base_score:.3f} | "
        f"cond={[p['cond_pct'] for p in val_base['per_k']]}",
        flush=True,
    )

    best_score = base_score
    best_eval = val_base
    best_epoch = 0
    best_weights = [(k, mx.array(v)) for k, v in tree_flatten(mtp.trainable_parameters())]
    mx.eval([v for _, v in best_weights])

    batch_seqs = int(cfg["batch_seqs"])
    steps_per_epoch = math.ceil(len(train_seqs) / batch_seqs)
    total_opt_steps = int(cfg["epochs"]) * steps_per_epoch
    warmup_steps = max(2, int(0.10 * total_opt_steps))
    lr_hi = float(cfg["lr"])
    lr_lo = float(cfg["min_lr"])

    def lr_schedule(step: int) -> float:
        if step < warmup_steps:
            return lr_hi * float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return lr_lo + 0.5 * (lr_hi - lr_lo) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    optimizer = optim.AdamW(
        learning_rate=lr_hi, betas=[0.9, 0.98], weight_decay=float(cfg["weight_decay"])
    )

    def seq_loss_fn(model: TrainableFlashMTP, seq: dict[str, Any]):
        return compute_seq_loss(
            model,
            seq,
            num_steps=num_steps,
            step_weights=step_weights,
            kl_weight=float(cfg["kl_weight"]),
            ce_weight=float(cfg["ce_weight"]),
            hidden_weight=0.0,
            stream_weight=0.0,
            kl_temp=1.0,
            detach_between_steps=False,
            include_prompt_kl=False,
        )

    vg = nn.value_and_grad(mtp, seq_loss_fn)
    opt_step = 0
    epoch_history = []
    for epoch in range(1, int(cfg["epochs"]) + 1):
        ep_t0 = time.perf_counter()
        order = list(range(len(train_seqs)))
        rng.shuffle(order)
        ep_losses: list[float] = []
        for b0 in range(0, len(order), batch_seqs):
            batch = [train_seqs[i] for i in order[b0 : b0 + batch_seqs]]
            acc_grads = None
            batch_loss = 0.0
            for seq in batch:
                (loss, _), grads = vg(mtp, seq)
                mx.eval(loss, grads)
                batch_loss += float(loss.item())
                acc_grads = grads if acc_grads is None else tree_map(lambda a, b: a + b, acc_grads, grads)
            inv_n = 1.0 / float(len(batch))
            acc_grads = tree_map(lambda g: g * inv_n, acc_grads)
            acc_grads, _ = clip_grad_norm(acc_grads, 1.0)
            optimizer.learning_rate = lr_schedule(opt_step)
            optimizer.update(mtp, acc_grads)
            mx.eval(mtp.parameters(), optimizer.state)
            ep_losses.append(batch_loss * inv_n)
            opt_step += 1

        val_res = evaluate_fast_multistep(mtp, val_seqs, max_k=num_steps, use_ste_eval=True)
        score = float(val_res["E_acc"][eval_key])
        ep_dt = time.perf_counter() - ep_t0
        improved = score >= best_score
        if improved:
            best_score = score
            best_eval = val_res
            best_epoch = epoch
            best_weights = [(k, mx.array(v)) for k, v in tree_flatten(mtp.trainable_parameters())]
            mx.eval([v for _, v in best_weights])
        epoch_history.append({
            "epoch": epoch,
            "train_loss": round(sum(ep_losses) / max(len(ep_losses), 1), 4),
            "val_E_acc": val_res["E_acc"],
            "elapsed_s": round(ep_dt, 2),
            "best": improved,
        })
        print(
            f"  [epoch {epoch}/{cfg['epochs']}] loss={epoch_history[-1]['train_loss']:.4f} "
            f"val {eval_key}={score:.3f} (best={best_score:.3f}@ep{best_epoch}) [{ep_dt:.1f}s]",
            flush=True,
        )

    mtp.update(tree_unflatten(best_weights))
    mx.eval(mtp.parameters())

    t_exp0 = time.perf_counter()
    mtp.export_checkpoint(out_dir)
    export_s = time.perf_counter() - t_exp0
    train_s = time.perf_counter() - t_train0
    total_s = time.perf_counter() - t_total0
    peak_gb = (mx.get_peak_memory() / 1e9) if hasattr(mx, "get_peak_memory") else None

    report = {
        "model_dir": str(model_dir),
        "out_dir": str(out_dir),
        "preset": args.preset,
        "adapter": args.adapter,
        "adapter_tensors_fused": adapter_fused,
        "from_donor_mtp": bool(resolved_info["from_donor"]),
        "donor_dir": str(resolved_info["donor_dir"]) if resolved_info["donor_dir"] else None,
        "mtp_export_prefix": resolved_info["mtp_export_prefix"],
        "norm_around_one": bool(resolved_info["norm_around_one"]),
        "train_seqs": len(train_seqs),
        "val_seqs": len(val_seqs),
        "train_gen_tokens": train_stats["total_gen_tokens"],
        "val_gen_tokens": val_stats["total_gen_tokens"],
        "num_steps": num_steps,
        "best_epoch": best_epoch,
        "val_base_E_acc": val_base["E_acc"],
        "val_best_E_acc": best_eval["E_acc"],
        "val_delta_E_acc": round(best_score - base_score, 4),
        "val_base_per_k": val_base["per_k"],
        "val_best_per_k": best_eval["per_k"],
        "epochs": epoch_history,
        "timing_s": {
            "load": round(load_s, 2),
            "rollout": round(rollout_s, 2),
            "train_and_eval": round(train_s - export_s, 2),
            "export": round(export_s, 2),
            "total": round(total_s, 2),
        },
        "peak_metal_gb": round(peak_gb, 2) if peak_gb is not None else None,
    }
    (out_dir / "mtp_realign_report.json").write_text(json.dumps(report, indent=2))
    print(
        f"[q3-distill] DONE in {total_s:.1f}s -> {out_dir} | "
        f"val {eval_key}: {base_score:.3f} -> {best_score:.3f} (ep{best_epoch})",
        flush=True,
    )

    if not args.keep_work and work_dir.exists() and work_dir != out_dir:
        shutil.rmtree(work_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
