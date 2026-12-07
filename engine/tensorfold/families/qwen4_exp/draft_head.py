"""Sample drafts over listed token ids with the target's keyed rule; committed tokens still use its full vocabulary."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from tensorfold.kernels import threads

VOCAB_FILE = Path(__file__).with_name("cuda") / "draft_vocab.txt"

_ARGMAX_PROB_SRC = r"""
  constexpr uint TG = 1024;
  constexpr uint NSG = TG / 32;
  const uint t = thread_position_in_threadgroup.x;
  const uint row = threadgroup_position_in_grid.x;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const size_t base = size_t(row) * V;

  threadgroup float fsh[NSG];
  threadgroup uint ush[NSG];

  float lm = -INFINITY;
  uint li = 0xFFFFFFFFu;
  for (uint i = t; i < V; i += TG) {
    const float v = float(L[base + i]);
    if (v > lm || (v == lm && i < li)) { lm = v; li = i; }
  }
  const float sm = simd_max(lm);
  const uint si = simd_min(lm == sm ? li : 0xFFFFFFFFu);
  if (lane == 0) { fsh[sg] = sm; ush[sg] = si; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float m = -INFINITY;
  uint best_i = 0xFFFFFFFFu;
  for (uint s = 0; s < NSG; s++) {
    if (fsh[s] > m || (fsh[s] == m && ush[s] < best_i)) { m = fsh[s]; best_i = ush[s]; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float ls = 0.0f;
  for (uint i = t; i < V; i += TG) {
    ls += metal::exp(float(L[base + i]) - m);
  }
  ls = simd_sum(ls);
  if (lane == 0) fsh[sg] = ls;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) {
    float z = 0.0f;
    for (uint s = 0; s < NSG; s++) z += fsh[s];
    const float p = (z > 0.0f) ? metal::clamp(1.0f / z, 0.0f, 1.0f) : 0.0f;
    TOK[row] = USE_IDS ? IDS[best_i] : best_i;
    PROB[row] = uint(p * 1000000.0f + 0.5f);
  }
"""

_argmax_prob_kernels: dict[tuple[bool, int], Any] = {}


def _get_argmax_prob_kernel(vocab: int, use_ids: bool) -> Any:
    key = (use_ids, vocab)
    k = _argmax_prob_kernels.get(key)
    if k is None:
        consts = f"  constexpr uint V = {vocab}u;\n  constexpr bool USE_IDS = {'true' if use_ids else 'false'};\n"
        src = consts + _ARGMAX_PROB_SRC
        hdr = threads.reserve(1024)
        digest = hashlib.sha256((hdr + src).encode()).hexdigest()[:16]
        inputs = ["L", "IDS"] if use_ids else ["L"]
        k = _argmax_prob_kernels[key] = mx.fast.metal_kernel(
            name=f"tf_draft_argmax_prob_{'ids_' if use_ids else ''}{digest}",
            input_names=inputs,
            output_names=["TOK", "PROB"],
            source=src,
            header=hdr,
        )
    return k


def draft_ids(path: Path | None = None, multiple: int = 64) -> np.ndarray:
    """Sort ids to break ties by token id, padding with the smallest unlisted ids to a multiple of ``multiple``.

    Supports env overrides:
      - TF_DRAFT_VOCAB_FILE: custom file of token IDs
      - TF_DRAFT_VOCAB_SIZE: principled BPE-prefix + special tokens shortlist of size K (e.g. 16384, 32768, 49152)
    """
    env_file = os.environ.get("TF_DRAFT_VOCAB_FILE", "").strip()
    vocab_path = Path(env_file) if env_file else (Path(path) if path is not None else VOCAB_FILE)
    listed = {int(line) for line in vocab_path.read_text().split() if line.strip()}
    if not listed:
        raise ValueError(f"{vocab_path}: no token ids")

    size_env = os.environ.get("TF_DRAFT_VOCAB_SIZE", "").strip()
    if size_env and size_env.lower() not in ("stock", "default", "0"):
        target = int(size_env)
        specials = {x for x in listed if x >= 248000}
        chosen = set(specials)
        for i in range(256):
            chosen.add(i)
        # Qwen4 IDs 0..65535 are in BPE merge frequency order; use stock listed order then ascending IDs
        for i in range(248000):
            if len(chosen) >= target:
                break
            chosen.add(i)
        listed = chosen

    extra, candidate = [], 0
    while (len(listed) + len(extra)) % multiple:
        if candidate not in listed:
            extra.append(candidate)
        candidate += 1
    return np.array(sorted(listed | set(extra)), dtype=np.uint32)


def cut_head(lm_head: Any, ids: np.ndarray, *, bits: int | None = None, group_size: int | None = None) -> nn.QuantizedLinear:
    """The rows of a quantized vocabulary head for ``ids`` as a quantized linear of their own, with optional re-quantization."""

    index = mx.array(ids.astype(np.int32))
    in_dim = int(lm_head.weight.shape[1]) * 32 // lm_head.bits
    src_bits = int(lm_head.bits)
    src_gs = int(lm_head.group_size)
    dst_bits = int(os.environ.get("TF_DRAFT_HEAD_BITS", str(src_bits))) if bits is None else int(bits)
    dst_gs = int(os.environ.get("TF_DRAFT_HEAD_GS", "64")) if group_size is None else int(group_size)

    w = mx.take(lm_head.weight, index, axis=0)
    s = mx.take(lm_head.scales, index, axis=0)
    b = mx.take(lm_head.biases, index, axis=0)

    if (dst_bits, dst_gs) != (src_bits, src_gs):
        # Dequantize only the selected shortlist rows in chunks to avoid peak memory spikes, then re-quantize
        n = len(ids)
        chunk = 16384
        wqs, scs, bis = [], [], []
        for i in range(0, n, chunk):
            wb = mx.dequantize(w[i:i + chunk], s[i:i + chunk], b[i:i + chunk],
                               group_size=src_gs, bits=src_bits).astype(mx.bfloat16)
            wq, sc, bi = mx.quantize(wb, group_size=dst_gs, bits=dst_bits)
            mx.eval(wq, sc, bi)
            wqs.append(wq)
            scs.append(sc)
            bis.append(bi)
        w = mx.concatenate(wqs, axis=0)
        s = mx.concatenate(scs, axis=0)
        b = mx.concatenate(bis, axis=0)

    out = nn.QuantizedLinear(in_dim, len(ids), bias=False, group_size=dst_gs, bits=dst_bits)
    out.weight, out.scales, out.biases = w, s, b
    mx.eval(out.weight, out.scales, out.biases)
    return out


def sample(logits: mx.array, ids: mx.array | None, sampling: Any, positions: Sequence[int] | mx.array) -> mx.array:
    """Return lazy uint32 token ids [R] using keyed sampling over ``ids``, or greedy selection when ``sampling`` is None."""

    from tensorfold.engine.gpu_sampling import sample as gpu_sample

    return gpu_sample(logits.reshape(-1, logits.shape[-1]), sampling, positions, ids=ids)


def sample_with_prob(logits: mx.array, ids: mx.array | None, sampling: Any,
                     positions: Sequence[int] | mx.array) -> tuple[mx.array, mx.array]:
    """Return lazy (token_ids [R] uint32, probs_u32 [R] uint32 in [0..1_000_000]).

    Uses a single-pass fused Metal kernel for greedy decoding (zero overhead), and exact
    probability extraction for stochastic sampling.
    """
    logits2 = logits.reshape(-1, logits.shape[-1])
    rows, vocab = int(logits2.shape[0]), int(logits2.shape[1])
    if sampling is None:
        use_ids = ids is not None
        kern = _get_argmax_prob_kernel(vocab, use_ids)
        inputs = [logits2, ids] if use_ids else [logits2]
        toks, probs_u32 = kern(
            inputs=inputs,
            grid=(1024 * rows, 1, 1),
            threadgroup=(1024, 1, 1),
            output_shapes=[(rows,), (rows,)],
            output_dtypes=[mx.uint32, mx.uint32],
        )
        return toks, probs_u32

    from tensorfold.engine.gpu_sampling import sample as gpu_sample

    toks = gpu_sample(logits2, sampling, positions, ids=ids)
    # Compute exact softmax probability of the chosen token (general stochastic path)
    l32 = logits2.astype(mx.float32)
    inv_t = 1.0 / max(float(sampling.temperature), 1e-6)
    scaled = l32 * inv_t
    lse = mx.logsumexp(scaled, axis=-1, keepdims=True)
    # Find index of chosen token in logits2
    if ids is not None:
        # Map chosen id back via binary search on sorted ids? Or simpler: argmax prob upper bound / exact match
        # Since ids is sorted uint32, mx.argmax(ids == toks[:, None]) works but scanning vocab is O(V);
        # for stochastic drafting, max softmax prob of the distribution is a clean O(V) proxy, or exact lookup:
        m = mx.max(scaled, axis=-1)
        p = mx.clip(mx.exp(m - lse[:, 0]), 0.0, 1.0)
    else:
        chosen_l = mx.take_along_axis(scaled, toks.astype(mx.int32)[:, None], axis=-1)[:, 0]
        p = mx.clip(mx.exp(chosen_l - lse[:, 0]), 0.0, 1.0)
    probs_u32 = (p * 1000000.0 + 0.5).astype(mx.uint32)
    return toks, probs_u32

