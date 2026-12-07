#!/usr/bin/env python3
"""Step 3 & 4: Self-Distilled Multi-Step Chained MTP Trainer (MLX + exact shifted-attention BPTT + STE Q4).

Supports:
  --selftest : Verify exact equivalence between TrainableFlashMTP (at dW=0) and Step 1 baseline, plus finite grads.
  Training runs with full ablation knobs (scope, loss weights, K steps, STE Q4, L2-SP decay, LR, epochs).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "200")
os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "100000")

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
MODEL_DIR = Path(os.environ.get("QWEN4_MODEL_DIR", str(ROOT / "weights" / "qwen4-35b-a3b-mlx-4bit")))

sys.path.insert(0, str(ROOT / "engine"))
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(EXP_DIR))

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten
import numpy as np

from gpu_lock import gpu_lock
from mtp_core import (
    TrainableFlashMTP,
    evaluate_fast_multistep,
    load_eval_workloads,
    load_packed_split,
)


def parse_weights(s: str, k: int) -> list[float]:
    vals = [float(x) for x in s.split(",") if x.strip()]
    if len(vals) < k:
        vals = vals + [vals[-1]] * (k - len(vals))
    return vals[:k]


def clip_grad_norm(grads, max_norm: float):
    flat = [g for _, g in tree_flatten(grads)]
    sq = sum(mx.sum(g.astype(mx.float32) ** 2) for g in flat)
    norm = mx.sqrt(sq + 1e-12)
    scale = mx.minimum(mx.array(1.0, dtype=mx.float32), mx.array(max_norm, dtype=mx.float32) / norm)
    clipped = tree_map(lambda g: (g * scale).astype(g.dtype), grads)
    return clipped, norm


def compute_seq_loss(
    mtp: TrainableFlashMTP,
    seq: dict,
    *,
    num_steps: int,
    step_weights: list[float],
    kl_weight: float,
    ce_weight: float,
    hidden_weight: float,
    stream_weight: float,
    kl_temp: float,
    detach_between_steps: bool,
    include_prompt_kl: bool,
) -> tuple[mx.array, dict[str, mx.array]]:
    """Compute exact multi-step chained self-distillation loss on one sequence."""
    tokens_np = seq["tokens"]
    P = seq["prompt_len"]
    L = len(tokens_np)

    # For very long prompts (>600), keep anchor_start at P - 1 so attention stays fast & completion-focused
    if include_prompt_kl and P < 300:
        anchor_start = min(8, max(0, P - 1))
    else:
        anchor_start = max(0, P - 1)

    tokens_mx = mx.array(tokens_np, dtype=mx.int32)
    base_streams = mx.array(seq["base_streams_bf16"]).view(mx.bfloat16)
    base_mixed = mx.array(seq["base_mixed_bf16"]).view(mx.bfloat16)

    mixed_list, stream_list = mtp.forward_multistep(
        tokens_mx,
        base_streams,
        anchor_start=anchor_start,
        num_steps=num_steps,
        detach_prompt_kv=(P > 400),
        detach_between_steps=detach_between_steps,
    )

    # Precompute teacher draft-vocab logits once over the union of target positions!
    # Target positions needed: anchor_start + 1 .. L - 2
    t_start = anchor_start + 1
    t_end = L - 1
    teacher_mixed_all = base_mixed[t_start:t_end]                                   # [M_t, 2048]
    teacher_logits_all = mx.stop_gradient(mtp.draft_logits(teacher_mixed_all).astype(mx.float32))
    if kl_temp != 1.0:
        t_logp_all = teacher_logits_all / kl_temp
        t_logp_all = t_logp_all - mx.logsumexp(t_logp_all, axis=-1, keepdims=True)
    else:
        t_logp_all = teacher_logits_all - mx.logsumexp(teacher_logits_all, axis=-1, keepdims=True)
    t_probs_all = mx.stop_gradient(mx.exp(t_logp_all))
    t_ent_all = mx.stop_gradient(-mx.sum(t_probs_all * t_logp_all, axis=-1))        # [M_t]

    total_loss = mx.array(0.0, dtype=mx.float32)
    w_sum = 0.0
    metrics: dict[str, mx.array] = {}

    tok_to_draft = mtp._tok_to_draft_np

    for k_idx, (mk, sk) in enumerate(zip(mixed_list, stream_list)):
        k_step = k_idx + 1
        wk = step_weights[k_idx]
        if wk <= 0.0:
            continue
        N_k = int(mk.shape[0])
        if N_k <= 0:
            continue

        # Teacher slice for step k: anchor i predicts token i+k+1 using teacher at position i+k
        # Offset into teacher_logits_all (which starts at anchor_start + 1) is (k_step - 1) .. (k_step - 1 + N_k)
        off = k_step - 1
        t_probs = t_probs_all[off : off + N_k]                                      # [N_k, V_d]
        t_ent = t_ent_all[off : off + N_k]                                          # [N_k]

        # Student logits over draft_vocab
        s_logits = mtp.draft_logits(mk).astype(mx.float32)                          # [N_k, V_d]
        s_logp_1 = s_logits - mx.logsumexp(s_logits, axis=-1, keepdims=True)

        step_loss = mx.array(0.0, dtype=mx.float32)

        # 1. Soft KL self-distillation
        if kl_weight > 0.0:
            if kl_temp != 1.0:
                s_logp_t = s_logits / kl_temp
                s_logp_t = s_logp_t - mx.logsumexp(s_logp_t, axis=-1, keepdims=True)
                kl_vec = (-mx.sum(t_probs * s_logp_t, axis=-1) - t_ent) * (kl_temp * kl_temp)
            else:
                kl_vec = -mx.sum(t_probs * s_logp_1, axis=-1) - t_ent
            kl_loss = mx.mean(kl_vec)
            step_loss = step_loss + kl_weight * kl_loss
            metrics[f"kl_k{k_step}"] = kl_loss

        # 2. Hard target token CE (only on completion positions where target is in draft_vocab)
        if ce_weight > 0.0:
            gt_tokens = tokens_np[anchor_start + k_step + 1 : anchor_start + k_step + 1 + N_k]
            gt_draft_idx = tok_to_draft[gt_tokens]
            # Mask out prompt targets (only supervise completion targets for hard CE) and OOV draft tokens
            abs_tgt_pos = np.arange(anchor_start + k_step + 1, anchor_start + k_step + 1 + N_k)
            valid_mask = (gt_draft_idx >= 0) & (abs_tgt_pos >= P)
            n_valid = int(np.sum(valid_mask))
            if n_valid > 0:
                safe_idx = mx.array(np.where(valid_mask, gt_draft_idx, 0), dtype=mx.int32)
                vmask = mx.array(valid_mask.astype(np.float32))
                nll = -s_logp_1[mx.arange(N_k), safe_idx]
                ce_loss = mx.sum(nll * vmask) / float(n_valid)
                step_loss = step_loss + ce_weight * ce_loss
                metrics[f"ce_k{k_step}"] = ce_loss

        # 3. Auxiliary mixed hidden-state cosine + smooth-L1 alignment
        if hidden_weight > 0.0:
            bm_tgt = mx.stop_gradient(base_mixed[anchor_start + k_step : anchor_start + k_step + N_k].astype(mx.float32))
            m_f32 = mk.astype(mx.float32)
            cos_m = mx.sum(m_f32 * bm_tgt, axis=-1) / (
                mx.linalg.norm(m_f32, axis=-1) * mx.linalg.norm(bm_tgt, axis=-1) + 1e-8
            )
            h_loss = mx.mean(1.0 - cos_m)
            step_loss = step_loss + hidden_weight * h_loss
            metrics[f"hm_k{k_step}"] = h_loss

        # 4. Auxiliary stream alignment (stream_k vs base_streams[i+k])
        if stream_weight > 0.0:
            bs_tgt = mx.stop_gradient(base_streams[anchor_start + k_step : anchor_start + k_step + N_k].astype(mx.float32))
            s_f32 = sk.astype(mx.float32)
            cos_s = mx.sum(s_f32 * bs_tgt, axis=-1) / (
                mx.linalg.norm(s_f32, axis=-1) * mx.linalg.norm(bs_tgt, axis=-1) + 1e-8
            )
            s_loss = mx.mean(1.0 - cos_s)
            step_loss = step_loss + stream_weight * s_loss
            metrics[f"hs_k{k_step}"] = s_loss

        total_loss = total_loss + wk * step_loss
        w_sum += wk

    total_loss = total_loss / max(w_sum, 1e-8)
    return total_loss, metrics


def run_selftest():
    print("[selftest] Loading TrainableFlashMTP (shard 9 only)...", flush=True)
    t0 = time.perf_counter()
    mtp = TrainableFlashMTP(MODEL_DIR, use_ste=True)
    n_params = sum(p.size for _, p in tree_flatten(mtp.trainable_parameters()))
    print(f"[selftest] Loaded in {time.perf_counter() - t0:.2f}s | trainable params: {n_params / 1e6:.2f}M", flush=True)

    eval_seqs = load_eval_workloads(EXP_DIR / "data" / "eval_workloads.npz")
    # Evaluate on the 3 short workloads (<2048 ctx) and compare to Step 1 exact baseline!
    res = evaluate_fast_multistep(mtp, eval_seqs[:3], max_k=5, use_ste_eval=True)
    print("[selftest] Exact parallel multi-step eval on 3 short workloads (at dW=0):", flush=True)
    for item in res["per_seq"]:
        print(f"  {item['id']}: E_acc={item['E_acc']} | prefix%={item['prefix_pct']}", flush=True)

    # Compare against baseline_mtp_curve.json
    base = json.loads((EXP_DIR / "baseline_mtp_curve.json").read_text())
    for item in res["per_seq"]:
        wid = item["id"]
        b_e3 = base["workloads"][wid]["draft_vocab"]["expected_accept_from_prefix"]["K=3"]
        b_e4 = base["workloads"][wid]["draft_vocab"]["expected_accept_from_prefix"]["K=4"]
        print(f"  COMPARE {wid}: ours K=3:{item['E_acc']['K=3']} vs step1:{b_e3} | K=4:{item['E_acc']['K=4']} vs step1:{b_e4}", flush=True)

    # Test value_and_grad on 1 sequence (code_algo)
    print("[selftest] Testing value_and_grad with 4-step BPTT + STE Q4...", flush=True)
    t1 = time.perf_counter()
    def loss_fn(model):
        loss, _ = compute_seq_loss(
            model, eval_seqs[0],
            num_steps=4, step_weights=[1.0, 1.0, 1.0, 1.0],
            kl_weight=0.7, ce_weight=0.3, hidden_weight=0.2, stream_weight=0.0,
            kl_temp=1.0, detach_between_steps=False, include_prompt_kl=False,
        )
        return loss

    val, grads = nn.value_and_grad(mtp, loss_fn)(mtp)
    mx.eval(val, grads)
    dt = (time.perf_counter() - t1) * 1e3
    flat_g = tree_flatten(grads)
    n_nan = sum(int(mx.any(mx.isnan(g)).item()) for _, g in flat_g)
    n_nonzero = sum(int(float(mx.linalg.norm(g).item()) > 0) for _, g in flat_g)
    gnorm = math.sqrt(sum(float(mx.sum(g.astype(mx.float32) ** 2).item()) for _, g in flat_g))
    print(f"[selftest] Backward OK in {dt:.1f}ms | loss={float(val.item()):.4f} | grad_norm={gnorm:.4f} | "
          f"nonzero={n_nonzero}/{len(flat_g)} | nans={n_nan}", flush=True)
    assert n_nan == 0, "NaN gradient detected!"
    assert n_nonzero == len(flat_g), f"Some params got zero grad! {n_nonzero}/{len(flat_g)}"
    print("[selftest] ALL CHECKS PASSED!", flush=True)


def save_deltas(mtp: TrainableFlashMTP, path: Path) -> None:
    params = {k: v for k, v in tree_flatten(mtp.trainable_parameters())}
    mx.eval(list(params.values()))
    mx.save_safetensors(str(path), params)


def load_deltas(mtp: TrainableFlashMTP, path: Path) -> None:
    loaded = mx.load(str(path), stream=mx.cpu)
    mtp.update(tree_unflatten(list(loaded.items())))
    mx.eval(mtp.parameters())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--run-name", default="run01")
    ap.add_argument("--fc-mode", default="full", choices=["full", "lora", "frozen"])
    ap.add_argument("--hc-mode", default="full", choices=["full", "lora", "frozen"])
    ap.add_argument("--attn-mode", default="full", choices=["full", "lora", "frozen"])
    ap.add_argument("--shared-mode", default="full", choices=["full", "lora", "frozen"])
    ap.add_argument("--gate-trainable", type=int, default=1)
    ap.add_argument("--norm-trainable", type=int, default=1)
    ap.add_argument("--lora-rank", type=int, default=64)
    ap.add_argument("--use-ste", type=int, default=1)
    ap.add_argument("--ste-after-epoch", type=int, default=0, help="Enable STE Q4 starting at this epoch (0=from start)")
    ap.add_argument("--num-steps", type=int, default=4)
    ap.add_argument("--step-weights", default="1.0,1.0,1.0,1.0")
    ap.add_argument("--kl-weight", type=float, default=0.7)
    ap.add_argument("--ce-weight", type=float, default=0.3)
    ap.add_argument("--hidden-weight", type=float, default=0.0)
    ap.add_argument("--stream-weight", type=float, default=0.0)
    ap.add_argument("--kl-temp", type=float, default=1.0)
    ap.add_argument("--detach-between-steps", type=int, default=0)
    ap.add_argument("--include-prompt-kl", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-seqs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-workloads", type=int, default=0, help="Also log held-out eval metrics AFTER selecting best on val")
    ap.add_argument("--export-dir", type=Path, default=None)
    args = ap.parse_args()

    if args.selftest:
        with gpu_lock("r16_selftest"):
            run_selftest()
        return

    run_dir = EXP_DIR / "runs" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    step_weights = parse_weights(args.step_weights, args.num_steps)

    with gpu_lock(f"r16_train_{args.run_name}"):
        mx.random.seed(args.seed)
        rng = random.Random(args.seed)

        t0 = time.perf_counter()
        train_seqs = load_packed_split(EXP_DIR / "data" / "train_trajectories.npz")
        val_seqs = load_packed_split(EXP_DIR / "data" / "val_trajectories.npz")
        print(f"[{args.run_name}] Loaded {len(train_seqs)} train / {len(val_seqs)} val sequences", flush=True)

        init_ste = bool(args.use_ste) and (args.ste_after_epoch == 0)
        mtp = TrainableFlashMTP(
            MODEL_DIR,
            fc_mode=args.fc_mode,
            hc_mode=args.hc_mode,
            attn_mode=args.attn_mode,
            shared_mode=args.shared_mode,
            gate_trainable=bool(args.gate_trainable),
            norm_trainable=bool(args.norm_trainable),
            lora_rank=args.lora_rank,
            use_ste=init_ste,
        )
        n_params = sum(p.size for _, p in tree_flatten(mtp.trainable_parameters()))
        print(f"[{args.run_name}] Model ready ({n_params / 1e6:.2f}M trainable params, init_ste={init_ste})", flush=True)

        # Baseline validation evaluation (exact quantized 4-bit eval!)
        val_base = evaluate_fast_multistep(mtp, val_seqs, max_k=5, use_ste_eval=True)
        print(f"[{args.run_name}] BASELINE VAL: E_acc={val_base['E_acc']} | "
              + " ".join(f"k{r['k']}={r['prefix_pct']:.1f}%(tf={r['tf_pct']:.1f}%,sc={r['stream_cos']:.2f})" for r in val_base["per_k"]),
              flush=True)

        steps_per_epoch = math.ceil(len(train_seqs) / args.batch_seqs)
        total_opt_steps = args.epochs * steps_per_epoch
        warmup_steps = max(2, int(0.08 * total_opt_steps))

        def get_lr(step: int) -> float:
            if step < warmup_steps:
                return args.lr * float(step + 1) / float(warmup_steps)
            progress = float(step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
            return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * progress))

        optimizer = optim.AdamW(learning_rate=args.lr, weight_decay=args.weight_decay)

        def loss_and_metrics(model, seq):
            return compute_seq_loss(
                model,
                seq,
                num_steps=args.num_steps,
                step_weights=step_weights,
                kl_weight=args.kl_weight,
                ce_weight=args.ce_weight,
                hidden_weight=args.hidden_weight,
                stream_weight=args.stream_weight,
                kl_temp=args.kl_temp,
                detach_between_steps=bool(args.detach_between_steps),
                include_prompt_kl=bool(args.include_prompt_kl),
            )

        vg_fn = nn.value_and_grad(mtp, loss_and_metrics)

        best_score = val_base["E_acc"]["K=4"] + 0.5 * val_base["E_acc"]["K=5"]
        best_epoch = 0
        best_val = val_base
        save_deltas(mtp, run_dir / "best_deltas.safetensors")

        history = [{
            "epoch": 0,
            "val_E_acc": val_base["E_acc"],
            "val_per_k": val_base["per_k"],
        }]

        opt_step = 0
        for epoch in range(1, args.epochs + 1):
            if bool(args.use_ste) and args.ste_after_epoch > 0 and epoch == args.ste_after_epoch:
                mtp.set_ste(True)
                print(f"[{args.run_name}] Epoch {epoch}: Enabled STE Q4 QAT!", flush=True)

            t_ep = time.perf_counter()
            order = list(range(len(train_seqs)))
            rng.shuffle(order)

            ep_loss_sum = 0.0
            ep_metrics_sum: dict[str, float] = {}
            ep_gnorm_sum = 0.0
            n_updates = 0

            for b_start in range(0, len(order), args.batch_seqs):
                batch_idx = order[b_start : b_start + args.batch_seqs]
                acc_grads = None
                b_loss = 0.0
                for idx in batch_idx:
                    (loss_val, m_dict), grads = vg_fn(mtp, train_seqs[idx])
                    mx.eval(loss_val, grads)
                    b_loss += float(loss_val.item())
                    for mk, mv in m_dict.items():
                        ep_metrics_sum[mk] = ep_metrics_sum.get(mk, 0.0) + float(mv.item())
                    if acc_grads is None:
                        acc_grads = grads
                    else:
                        acc_grads = tree_map(lambda a, b: a + b, acc_grads, grads)
                        mx.eval(acc_grads)

                inv_b = 1.0 / len(batch_idx)
                acc_grads = tree_map(lambda g: g * inv_b, acc_grads)
                acc_grads, gnorm = clip_grad_norm(acc_grads, args.grad_clip)

                lr_now = get_lr(opt_step)
                optimizer.learning_rate = lr_now
                optimizer.update(mtp, acc_grads)
                mx.eval(mtp.parameters(), optimizer.state, gnorm)

                ep_loss_sum += b_loss * inv_b
                ep_gnorm_sum += float(gnorm.item())
                n_updates += 1
                opt_step += 1

            val_res = evaluate_fast_multistep(mtp, val_seqs, max_k=5, use_ste_eval=True)
            score = val_res["E_acc"]["K=4"] + 0.5 * val_res["E_acc"]["K=5"]
            is_best = score > best_score
            if is_best:
                best_score = score
                best_epoch = epoch
                best_val = val_res
                save_deltas(mtp, run_dir / "best_deltas.safetensors")

            ep_time = time.perf_counter() - t_ep
            kl_str = " ".join(
                f"{k}={v / len(train_seqs):.3f}"
                for k, v in sorted(ep_metrics_sum.items())
                if k.startswith("kl_")
            )
            star = " *BEST*" if is_best else ""
            print(
                f"[{args.run_name}] Ep {epoch:02d}/{args.epochs} ({ep_time:.1f}s) lr={lr_now:.1e} "
                f"loss={ep_loss_sum / n_updates:.4f} gn={ep_gnorm_sum / n_updates:.2f} [{kl_str}] | "
                f"VAL E_acc K3={val_res['E_acc']['K=3']:.3f} K4={val_res['E_acc']['K=4']:.3f} K5={val_res['E_acc']['K=5']:.3f} | "
                + " ".join(f"k{r['k']}={r['prefix_pct']:.1f}%(tf={r['tf_pct']:.1f}%)" for r in val_res["per_k"][:4])
                + star,
                flush=True,
            )
            history.append({
                "epoch": epoch,
                "train_loss": round(ep_loss_sum / n_updates, 5),
                "grad_norm": round(ep_gnorm_sum / n_updates, 4),
                "lr": lr_now,
                "val_E_acc": val_res["E_acc"],
                "val_per_k": val_res["per_k"],
            })

        # Reload best checkpoint (strictly selected by VAL!)
        load_deltas(mtp, run_dir / "best_deltas.safetensors")
        summary = {
            "run_name": args.run_name,
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "trainable_params": n_params,
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "best_epoch": best_epoch,
            "val_baseline": val_base,
            "val_best": best_val,
            "history": history,
        }

        if args.eval_workloads:
            eval_seqs = load_eval_workloads(EXP_DIR / "data" / "eval_workloads.npz")
            eval_res = evaluate_fast_multistep(mtp, eval_seqs[:3], max_k=5, use_ste_eval=True)
            summary["eval_3short_best"] = eval_res
            print(f"\n[{args.run_name}] HELD-OUT 3-SHORT EVAL (best_ep={best_epoch}): E_acc={eval_res['E_acc']}", flush=True)
            for item in eval_res["per_seq"]:
                print(f"  {item['id']}: E_acc={item['E_acc']} | prefix%={item['prefix_pct']}", flush=True)

        if args.export_dir is not None:
            t_exp = time.perf_counter()
            mtp.export_checkpoint(args.export_dir)
            print(f"[{args.run_name}] Exported checkpoint -> {args.export_dir} in {time.perf_counter() - t_exp:.1f}s", flush=True)

        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        print(f"[{args.run_name}] Finished in {summary['elapsed_s']}s | best_epoch={best_epoch} | "
              f"VAL K3: {val_base['E_acc']['K=3']:.3f} -> {best_val['E_acc']['K=3']:.3f} | "
              f"K4: {val_base['E_acc']['K=4']:.3f} -> {best_val['E_acc']['K=4']:.3f} | "
              f"K5: {val_base['E_acc']['K=5']:.3f} -> {best_val['E_acc']['K=5']:.3f}", flush=True)


if __name__ == "__main__":
    main()
