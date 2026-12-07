#!/usr/bin/env python3
"""Exact teacher-forced Perplexity (PPL) and KL-divergence evaluator for MLX Qwen4-35B-A3B checkpoints."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_suite import PPL_PASSAGES
from gpu_lock import gpu_lock


def evaluate_mlx_ppl(model_dir: Path, *, ref_logits_path: Path | None = None, save_ref_path: Path | None = None,
                     tf_pkg_path: str | None = None) -> dict:
    if tf_pkg_path:
        sys.path.insert(0, tf_pkg_path)
    os.environ.setdefault("TF_FLASH_FUSED", "0")
    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np
    from tensorfold.families.qwen4_exp import model as q4

    model, tok = q4.load(model_dir)
    total_nll = 0.0
    total_tokens = 0
    per_passage = []
    saved_lps = {}
    ref_lps = np.load(ref_logits_path) if (ref_logits_path and ref_logits_path.exists()) else None
    kl_sum = 0.0
    kl_count = 0
    top1_match = 0

    for idx, text in enumerate(PPL_PASSAGES):
        ids = tok.encode(text, add_special_tokens=False)
        if len(ids) < 2:
            continue
        cache = model.make_cache()
        logits = model(np.array([ids[:-1]], dtype=np.int64), cache)[0].astype(mx.float32)  # [L-1, V]
        log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        targets = mx.array(ids[1:], dtype=mx.int32)
        tok_lps = log_probs[mx.arange(len(ids) - 1), targets]
        preds = mx.argmax(logits, axis=-1)
        mx.eval(tok_lps, preds)
        nll = float(-mx.sum(tok_lps).item())
        ntok = len(ids) - 1
        total_nll += nll
        total_tokens += ntok
        per_passage.append({"id": idx, "tokens": ntok, "ppl": round(math.exp(nll / ntok), 4)})

        if save_ref_path is not None:
            saved_lps[f"p{idx}_preds"] = np.array(preds, dtype=np.int32)
            saved_lps[f"p{idx}_nll"] = np.array(tok_lps, dtype=np.float32)
        if ref_lps is not None and f"p{idx}_preds" in ref_lps:
            rp = ref_lps[f"p{idx}_preds"]
            rn = ref_lps[f"p{idx}_nll"]
            cur_p = np.array(preds, dtype=np.int32)
            cur_n = np.array(tok_lps, dtype=np.float32)
            top1_match += int(np.sum(rp == cur_p))
            kl_sum += float(np.sum(np.abs(cur_n - rn)))
            kl_count += len(rp)

    if save_ref_path is not None:
        save_ref_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(save_ref_path, **saved_lps)

    res = {
        "model_dir": str(model_dir),
        "ppl": round(math.exp(total_nll / max(total_tokens, 1)), 4),
        "avg_nll": round(total_nll / max(total_tokens, 1), 6),
        "tokens": total_tokens,
        "passages": per_passage,
    }
    if kl_count > 0:
        res["top1_agreement_pct"] = round(100.0 * top1_match / kl_count, 2)
        res["mean_abs_nll_diff"] = round(kl_sum / kl_count, 5)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--save-ref", type=Path, default=None)
    ap.add_argument("--ref", type=Path, default=Path(__file__).resolve().parent.parent / "results" / "mlx_4bit_ppl_ref.npz")
    ap.add_argument("--tf-pkg", default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--no-lock", action="store_true")
    args = ap.parse_args()

    def run():
        res = evaluate_mlx_ppl(args.model_dir, ref_logits_path=None if args.save_ref else args.ref,
                               save_ref_path=args.save_ref, tf_pkg_path=args.tf_pkg)
        print(json.dumps(res, indent=2))
        if args.out:
            args.out.write_text(json.dumps(res, indent=2) + "\n")

    if args.no_lock:
        run()
    else:
        with gpu_lock(f"mlx_ppl:{args.model_dir.name}"):
            run()


if __name__ == "__main__":
    main()
