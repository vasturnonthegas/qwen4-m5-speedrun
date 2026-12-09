"""Request-owned target probabilities, keyed by absolute position across replay."""

from __future__ import annotations

import math
from typing import Any, Sequence


class Probabilities:
    def __init__(self, top: int, start: int, count: int):
        self.top, self.start, self.count = int(top), int(start), int(count)
        self.rows: dict[int, dict[str, Any]] = {}

    def add(self, positions, tokens, values, top_ids, top_values):
        for pos, token, value, ids, scores in zip(positions, tokens, values, top_ids, top_values, strict=True):
            if not self.start <= pos < self.start + self.count:
                continue
            if not all(math.isfinite(x) for x in (value, *scores)):
                raise RuntimeError("target log probabilities are not finite")
            row = {"id": int(token), "logprob": float(value), "top": list(zip(ids, scores, strict=True))}
            old = self.rows.get(pos)
            if old is not None and old != row:
                raise RuntimeError("a replay changed the target log probabilities")
            self.rows[pos] = row

    def emitted(self, tokens):
        rows = [self.rows[self.start + i] for i in range(len(tokens))]
        if [row["id"] for row in rows] != list(tokens):
            raise RuntimeError("target probabilities do not match emitted tokens")
        return rows


def capture_mlx(
    logits: Any,
    tokens: Sequence[int],
    positions: Sequence[int],
    probabilities: Probabilities | None,
    rows: Sequence[int] | None = None,
) -> None:
    """Capture exact FP32 target log probabilities for accepted MLX rows without mutating ``logits``."""

    if probabilities is None or not tokens:
        return
    import mlx.core as mx

    if logits.ndim == 3:
        logits = logits.reshape(-1, logits.shape[-1])
    elif logits.ndim == 1:
        logits = logits[None, :]
    if rows is not None:
        logits = logits[mx.array([int(r) for r in rows], dtype=mx.int32)]
    if int(logits.shape[0]) != len(tokens):
        raise ValueError(f"capture_mlx expected {len(tokens)} rows, got {int(logits.shape[0])}")
    vocab = int(logits.shape[-1])
    f32 = logits.astype(mx.float32)
    lse = mx.logsumexp(f32, axis=-1)
    tok_ids = [int(t) for t in tokens]
    chosen_arr = mx.array(tok_ids, dtype=mx.int32)[:, None]
    chosen_lp = mx.take_along_axis(f32, chosen_arr, axis=-1)[:, 0] - lse
    count = min(max(0, int(probabilities.top)), vocab)
    if count > 0:
        part = mx.argpartition(-f32, kth=count - 1, axis=-1)[:, :count]
        part_vals = mx.take_along_axis(f32, part, axis=-1)
        order = mx.argsort(-part_vals, axis=-1)
        top_idx = mx.take_along_axis(part, order, axis=-1)
        top_lp = mx.take_along_axis(part_vals, order, axis=-1) - lse[:, None]
        mx.eval(chosen_lp, top_idx, top_lp)
        alternatives = [[int(idx) for idx in row] for row in top_idx.tolist()]
        scores = [[float(val) for val in row] for row in top_lp.tolist()]
    else:
        mx.eval(chosen_lp)
        alternatives = [[] for _ in tok_ids]
        scores = [[] for _ in tok_ids]
    chosen = [float(val) for val in chosen_lp.tolist()]
    probabilities.add([int(p) for p in positions], tok_ids, chosen, alternatives, scores)
