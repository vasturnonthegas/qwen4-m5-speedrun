#!/usr/bin/env python3
"""Step 4 (v3): Unified single-lock pipeline:
  1. Generate 176 additional disjoint self-distillation trajectories (total 264 train seqs, ~40K gen toks)
  2. Run 4 K=5/6 full-dense multi-step self-distillation configs on all 264 train seqs
  3. Select strictly on 12 disjoint val seqs and export ckpt_v3_best.
"""
from __future__ import annotations

import gc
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
from mlx.utils import tree_flatten, tree_map

from gpu_lock import gpu_lock
from mtp_core import (
    TrainableFlashMTP,
    evaluate_fast_multistep,
    load_eval_workloads,
    load_packed_split,
)
from prompts_bank_v3 import TRAIN_PROMPTS_V3_EXTRA
from step2_generate_dataset import rollout_one, save_split
from train_mtp import clip_grad_norm, compute_seq_loss, load_deltas, save_deltas


CONFIGS = [
    {
        "name": "v3_full_k5_lr3e5_kl_componly",
        "desc": "264 seqs, Full 52M, K=5, w=[5.0,2.0,1.2,0.8,0.5], Pure KL, lr=3e-5, STE Q4, comp-only",
        "fc_mode": "full", "hc_mode": "full", "attn_mode": "full", "shared_mode": "full",
        "gate_trainable": True, "norm_trainable": True, "lora_rank": 32,
        "use_ste": True, "ste_after_epoch": 0,
        "num_steps": 5, "step_weights": [5.0, 2.0, 1.2, 0.8, 0.5],
        "kl_weight": 1.0, "ce_weight": 0.0, "hidden_weight": 0.0, "stream_weight": 0.0,
        "kl_temp": 1.0, "detach_between_steps": False, "include_prompt_kl": False,
        "epochs": 8, "batch_seqs": 4, "lr": 3e-5, "min_lr": 2e-6, "weight_decay": 0.05,
    },
    {
        "name": "v3_full_k5_lr3e5_kl_promptkl",
        "desc": "264 seqs, Full 52M, K=5, w=[5.0,2.0,1.2,0.8,0.5], Pure KL, lr=3e-5, STE Q4, prompt_kl=1",
        "fc_mode": "full", "hc_mode": "full", "attn_mode": "full", "shared_mode": "full",
        "gate_trainable": True, "norm_trainable": True, "lora_rank": 32,
        "use_ste": True, "ste_after_epoch": 0,
        "num_steps": 5, "step_weights": [5.0, 2.0, 1.2, 0.8, 0.5],
        "kl_weight": 1.0, "ce_weight": 0.0, "hidden_weight": 0.0, "stream_weight": 0.0,
        "kl_temp": 1.0, "detach_between_steps": False, "include_prompt_kl": True,
        "epochs": 8, "batch_seqs": 4, "lr": 3e-5, "min_lr": 2e-6, "weight_decay": 0.05,
    },
    {
        "name": "v3_full_k6_lr4e5_klce_componly",
        "desc": "264 seqs, Full 52M, K=6, w=[5.5,2.2,1.4,1.0,0.7,0.5], 0.85 KL + 0.15 CE, lr=4e-5, STE Q4, comp-only",
        "fc_mode": "full", "hc_mode": "full", "attn_mode": "full", "shared_mode": "full",
        "gate_trainable": True, "norm_trainable": True, "lora_rank": 32,
        "use_ste": True, "ste_after_epoch": 0,
        "num_steps": 6, "step_weights": [5.5, 2.2, 1.4, 1.0, 0.7, 0.5],
        "kl_weight": 0.85, "ce_weight": 0.15, "hidden_weight": 0.0, "stream_weight": 0.0,
        "kl_temp": 1.0, "detach_between_steps": False, "include_prompt_kl": False,
        "epochs": 8, "batch_seqs": 4, "lr": 4e-5, "min_lr": 2e-6, "weight_decay": 0.05,
    },
    {
        "name": "v3_full_k6_bf16toSte_lr4e5_kl",
        "desc": "264 seqs, Full 52M, K=6, w=[5.5,2.2,1.4,1.0,0.7,0.5], Pure KL, BF16 ep1-4 -> STE Q4 ep5-9, lr=4e-5, comp-only",
        "fc_mode": "full", "hc_mode": "full", "attn_mode": "full", "shared_mode": "full",
        "gate_trainable": True, "norm_trainable": True, "lora_rank": 32,
        "use_ste": True, "ste_after_epoch": 5,
        "num_steps": 6, "step_weights": [5.5, 2.2, 1.4, 1.0, 0.7, 0.5],
        "kl_weight": 1.0, "ce_weight": 0.0, "hidden_weight": 0.0, "stream_weight": 0.0,
        "kl_temp": 1.0, "detach_between_steps": False, "include_prompt_kl": False,
        "epochs": 9, "batch_seqs": 4, "lr": 4e-5, "min_lr": 2e-6, "weight_decay": 0.05,
    },
]


def ensure_v3_extra_data(data_dir: Path) -> None:
    out_path = data_dir / "train_v3_extra.npz"
    if out_path.exists():
        print(f"[v3_pipe] Reusing existing {out_path}", flush=True)
        return
    t0 = time.perf_counter()
    from tensorfold.families.qwen4_exp.runtime import load as load_runtime

    print(f"[v3_pipe] Generating {len(TRAIN_PROMPTS_V3_EXTRA)} extra disjoint trajectories...", flush=True)
    runtime, tok = load_runtime(MODEL_DIR, drafts=0)
    print(f"[v3_pipe] Base model loaded in {time.perf_counter() - t0:.1f}s", flush=True)

    eos_ids = set(getattr(tok, "eos_token_ids", []) or [])
    for stop_s in ("<|im_end|>", "<|endoftext|>"):
        ids = tok.encode(stop_s, add_special_tokens=False)
        if len(ids) == 1:
            eos_ids.add(int(ids[0]))

    items = []
    t_gen = time.perf_counter()
    gen_tok_cnt = 0
    for idx, spec in enumerate(TRAIN_PROMPTS_V3_EXTRA):
        traj = rollout_one(runtime, tok, eos_ids, spec["prompt"], spec["max_tokens"])
        items.append((spec, traj))
        gen_tok_cnt += len(traj["gen_ids"])
        if (idx + 1) % 25 == 0 or idx + 1 == len(TRAIN_PROMPTS_V3_EXTRA):
            elapsed = time.perf_counter() - t_gen
            print(
                f"  [v3_extra] {idx + 1:3d}/{len(TRAIN_PROMPTS_V3_EXTRA)} ({spec['id']}, "
                f"P={len(traj['prompt_ids'])}, G={len(traj['gen_ids'])}) | "
                f"cum_gen={gen_tok_cnt} toks | {gen_tok_cnt / elapsed:.1f} gen tok/s",
                flush=True,
            )

    stats = save_split(out_path, items)
    stats["total_elapsed_s"] = round(time.perf_counter() - t0, 1)
    (data_dir / "dataset_v3_extra_summary.json").write_text(json.dumps(stats, indent=2))
    print(f"[v3_pipe] Generated {out_path}: {json.dumps(stats)}", flush=True)

    # Free the 22 GB base model completely before MTP training!
    del runtime, tok, items
    gc.collect()
    mx.clear_cache()


def run_one(cfg: dict, train_seqs: list[dict], val_seqs: list[dict], seed: int = 42) -> dict:
    name = cfg["name"]
    run_dir = EXP_DIR / "runs" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    mx.random.seed(seed)
    rng = random.Random(seed)

    t0 = time.perf_counter()
    init_ste = bool(cfg["use_ste"]) and (cfg["ste_after_epoch"] == 0)
    mtp = TrainableFlashMTP(
        MODEL_DIR,
        fc_mode=cfg["fc_mode"],
        hc_mode=cfg["hc_mode"],
        attn_mode=cfg["attn_mode"],
        shared_mode=cfg["shared_mode"],
        gate_trainable=cfg["gate_trainable"],
        norm_trainable=cfg["norm_trainable"],
        lora_rank=cfg["lora_rank"],
        use_ste=init_ste,
    )
    n_params = sum(p.size for _, p in tree_flatten(mtp.trainable_parameters()))
    print(f"\n==================== {name} ({n_params/1e6:.2f}M params) ====================", flush=True)
    print(f"  {cfg['desc']}", flush=True)

    val_base = evaluate_fast_multistep(mtp, val_seqs, max_k=6, use_ste_eval=True)
    print(
        f"  [base] VAL K3={val_base['E_acc']['K=3']:.3f} K4={val_base['E_acc']['K=4']:.3f} "
        f"K5={val_base['E_acc']['K=5']:.3f} K6={val_base['E_acc']['K=6']:.3f}",
        flush=True,
    )

    steps_per_epoch = math.ceil(len(train_seqs) / cfg["batch_seqs"])
    total_opt_steps = cfg["epochs"] * steps_per_epoch
    warmup_steps = max(4, int(0.08 * total_opt_steps))

    def get_lr(step: int) -> float:
        if step < warmup_steps:
            return cfg["lr"] * float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return cfg["min_lr"] + 0.5 * (cfg["lr"] - cfg["min_lr"]) * (1.0 + math.cos(math.pi * prog))

    optimizer = optim.AdamW(learning_rate=cfg["lr"], weight_decay=cfg["weight_decay"])

    def loss_and_metrics(model, seq):
        return compute_seq_loss(
            model, seq,
            num_steps=cfg["num_steps"],
            step_weights=cfg["step_weights"],
            kl_weight=cfg["kl_weight"],
            ce_weight=cfg["ce_weight"],
            hidden_weight=cfg["hidden_weight"],
            stream_weight=cfg["stream_weight"],
            kl_temp=cfg["kl_temp"],
            detach_between_steps=cfg["detach_between_steps"],
            include_prompt_kl=cfg["include_prompt_kl"],
        )

    vg_fn = nn.value_and_grad(mtp, loss_and_metrics)

    def val_score(v: dict) -> float:
        return 0.25 * v["E_acc"]["K=3"] + 0.35 * v["E_acc"]["K=4"] + 0.25 * v["E_acc"]["K=5"] + 0.15 * v["E_acc"]["K=6"]

    best_score = val_score(val_base)
    best_epoch = 0
    best_val = val_base
    save_deltas(mtp, run_dir / "best_deltas.safetensors")

    history = [{"epoch": 0, "val_E_acc": val_base["E_acc"], "val_per_k": val_base["per_k"]}]
    opt_step = 0

    for epoch in range(1, cfg["epochs"] + 1):
        if cfg["use_ste"] and cfg["ste_after_epoch"] > 0 and epoch == cfg["ste_after_epoch"]:
            mtp.set_ste(True)
            print(f"  [ep {epoch:02d}] Enabled STE Q4!", flush=True)

        t_ep = time.perf_counter()
        order = list(range(len(train_seqs)))
        rng.shuffle(order)

        ep_loss = 0.0
        ep_kl = {k: 0.0 for k in range(1, cfg["num_steps"] + 1)}
        n_upd = 0
        for b_start in range(0, len(order), cfg["batch_seqs"]):
            batch_idx = order[b_start : b_start + cfg["batch_seqs"]]
            acc_grads = None
            b_loss = 0.0
            for idx in batch_idx:
                (loss_val, m_dict), grads = vg_fn(mtp, train_seqs[idx])
                mx.eval(loss_val, grads)
                b_loss += float(loss_val.item())
                for k_s in range(1, cfg["num_steps"] + 1):
                    if f"kl_k{k_s}" in m_dict:
                        ep_kl[k_s] += float(m_dict[f"kl_k{k_s}"].item())
                if acc_grads is None:
                    acc_grads = grads
                else:
                    acc_grads = tree_map(lambda a, b: a + b, acc_grads, grads)
                    mx.eval(acc_grads)
            inv_b = 1.0 / len(batch_idx)
            acc_grads = tree_map(lambda g: g * inv_b, acc_grads)
            acc_grads, gnorm = clip_grad_norm(acc_grads, 1.0)
            lr_now = get_lr(opt_step)
            optimizer.learning_rate = lr_now
            optimizer.update(mtp, acc_grads)
            mx.eval(mtp.parameters(), optimizer.state, gnorm)
            ep_loss += b_loss * inv_b
            n_upd += 1
            opt_step += 1

        val_res = evaluate_fast_multistep(mtp, val_seqs, max_k=6, use_ste_eval=True)
        sc = val_score(val_res)
        is_best = sc > best_score
        if is_best:
            best_score = sc
            best_epoch = epoch
            best_val = val_res
            save_deltas(mtp, run_dir / "best_deltas.safetensors")

        dw_fc = float(mx.mean(mx.abs(mtp.fc_hidden.effective_weight_fp32() - mtp.fc_hidden._w0)).item())
        kl_s = " ".join(f"k{k}={ep_kl[k]/len(train_seqs):.2f}" for k in range(1, min(6, cfg["num_steps"] + 1)))
        star = " *BEST*" if is_best else ""
        print(
            f"  Ep {epoch:02d}/{cfg['epochs']} ({time.perf_counter()-t_ep:4.1f}s) lr={lr_now:.1e} "
            f"loss={ep_loss/n_upd:.3f} [{kl_s}] |dw_fc|={dw_fc:.5f} | "
            f"VAL K3={val_res['E_acc']['K=3']:.3f} K4={val_res['E_acc']['K=4']:.3f} "
            f"K5={val_res['E_acc']['K=5']:.3f} K6={val_res['E_acc']['K=6']:.3f} | "
            + " ".join(f"k{r['k']}={r['prefix_pct']:.1f}%" for r in val_res["per_k"][:5])
            + star,
            flush=True,
        )
        history.append({
            "epoch": epoch,
            "train_loss": round(ep_loss / n_upd, 5),
            "val_E_acc": val_res["E_acc"],
            "val_per_k": val_res["per_k"],
        })

    summary = {
        "name": name,
        "cfg": cfg,
        "trainable_params": n_params,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "best_epoch": best_epoch,
        "best_score": round(best_score, 4),
        "val_baseline": val_base,
        "val_best": best_val,
        "history": history,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"  ==> {name} DONE in {summary['elapsed_s']}s | best_ep={best_epoch} | "
        f"VAL K3={best_val['E_acc']['K=3']:.3f} K4={best_val['E_acc']['K=4']:.3f} "
        f"K5={best_val['E_acc']['K=5']:.3f} K6={best_val['E_acc']['K=6']:.3f}",
        flush=True,
    )
    del mtp
    gc.collect()
    mx.clear_cache()
    return summary


def main():
    data_dir = EXP_DIR / "data"
    with gpu_lock("r16_v3_pipeline"):
        ensure_v3_extra_data(data_dir)

        train_1 = load_packed_split(data_dir / "train_trajectories.npz")
        train_2 = load_packed_split(data_dir / "train_v3_extra.npz")
        train_seqs = train_1 + train_2
        val_seqs = load_packed_split(data_dir / "val_trajectories.npz")
        tot_gen = sum(s["gen_len"] for s in train_seqs)
        print(f"[v3_pipe] Loaded {len(train_seqs)} train seqs ({tot_gen} gen toks) / {len(val_seqs)} val seqs", flush=True)

        results = [run_one(cfg, train_seqs, val_seqs) for cfg in CONFIGS]
        winner = max(results, key=lambda r: r["best_score"])

        print("\n================ SWEEP V3 LEADERBOARD (12 DISJOINT VAL SEQS) ================", flush=True)
        b_v = results[0]["val_baseline"]["E_acc"]
        print(f"  {'BASELINE (untouched)':36s} | K1={b_v['K=1']:.3f} K3={b_v['K=3']:.3f} K4={b_v['K=4']:.3f} K5={b_v['K=5']:.3f} K6={b_v['K=6']:.3f}", flush=True)
        for r in sorted(results, key=lambda x: -x["best_score"]):
            v = r["val_best"]["E_acc"]
            pk = r["val_best"]["per_k"]
            tag = " <-- WINNER" if r["name"] == winner["name"] else ""
            print(
                f"  {r['name']:36s} | K1={v['K=1']:.3f} K3={v['K=3']:.3f} K4={v['K=4']:.3f} K5={v['K=5']:.3f} K6={v['K=6']:.3f} "
                f"(ep={r['best_epoch']:2d}, k1..5={[round(x['prefix_pct'],1) for x in pk[:5]]}){tag}",
                flush=True,
            )

        wcfg = winner["cfg"]
        mtp = TrainableFlashMTP(
            MODEL_DIR,
            fc_mode=wcfg["fc_mode"],
            hc_mode=wcfg["hc_mode"],
            attn_mode=wcfg["attn_mode"],
            shared_mode=wcfg["shared_mode"],
            gate_trainable=wcfg["gate_trainable"],
            norm_trainable=wcfg["norm_trainable"],
            lora_rank=wcfg["lora_rank"],
            use_ste=True,
        )
        load_deltas(mtp, EXP_DIR / "runs" / winner["name"] / "best_deltas.safetensors")

        eval_seqs = load_eval_workloads(data_dir / "eval_workloads.npz")
        eval_res = evaluate_fast_multistep(mtp, eval_seqs[:3], max_k=6, use_ste_eval=True)
        print(f"\n[v3_pipe] WINNER ({winner['name']}) on held-out 3-short speed workloads:", flush=True)
        for item in eval_res["per_seq"]:
            print(f"  {item['id']:12s}: E_acc={item['E_acc']} | prefix%={item['prefix_pct']}", flush=True)
        print("  AVG per-k: " + " | ".join(
            f"k{r['k']}: pref={r['prefix_pct']:.1f}% tf={r['tf_pct']:.1f}% sc={r['stream_cos']:.3f}"
            for r in eval_res["per_k"]
        ), flush=True)

        ckpt_dir = EXP_DIR / "ckpt_v3_best"
        mtp.export_checkpoint(ckpt_dir)
        print(f"[v3_pipe] Exported winning checkpoint -> {ckpt_dir}", flush=True)

        board = {
            "winner": winner["name"],
            "val_baseline": results[0]["val_baseline"],
            "runs": [
                {
                    "name": r["name"],
                    "desc": r["cfg"]["desc"],
                    "trainable_params": r["trainable_params"],
                    "best_epoch": r["best_epoch"],
                    "best_score": r["best_score"],
                    "elapsed_s": r["elapsed_s"],
                    "val_E_acc": r["val_best"]["E_acc"],
                    "val_per_k": r["val_best"]["per_k"],
                }
                for r in results
            ],
            "winner_heldout_3short": eval_res,
        }
        (EXP_DIR / "sweep_v3_leaderboard.json").write_text(json.dumps(board, indent=2))


if __name__ == "__main__":
    main()
