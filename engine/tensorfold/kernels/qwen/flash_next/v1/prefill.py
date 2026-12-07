"""Sparse attention for prompt chunks: the decode's block selection, then grouped-query attention."""

from __future__ import annotations

import math
from functools import partial
from typing import Any

import mlx.core as mx

from tensorfold.kernels.qwen.flash_next.v1 import attention, base
from tensorfold.kernels.qwen.flash_next.v1.base import consts, ints

DENSE_KEYS = 4096                             # up to this many keys MLX's dense attention is cheaper for a chunk
PARTS = 4                                     # parts a row's key list is cut into (a chunk's rows fill the GPU)
TK = 16                                       # keys a tile

_ATTN_GQA_PARTS = r"""
  // Threadgroup (kvh, r, part): KV head kvh's G query heads, HS a simdgroup (each key and value read from threadgroup
  // memory serves HS heads), over one part of row r's key list. Each head's sums run as with one head a simdgroup.
  constexpr int G = H / KVH;
  constexpr int PER = D / 32;                 // 8 output dims a lane
  constexpr int HALF = D / 2;
  constexpr int KP = D + 8;                   // padded key rows, 16-byte aligned
  constexpr int VEC = D / 8;                  // 16-byte vectors a row
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const int t = int(thread_position_in_threadgroup.x);
  const int nt = int(threads_per_threadgroup.x);
  const int kvh = int(threadgroup_position_in_grid.x);
  const int r = int(threadgroup_position_in_grid.y);
  const int part = int(threadgroup_position_in_grid.z);
  const int n = NK[r];
  const int lo = int((long(part) * n) / P), hi = int((long(part + 1) * n) / P);
  const bool sparse = SPARSE[r] != 0;
  const size_t cap = size_t(Kc_shape[2]);
  const device uint4* kbase = (const device uint4*)(Kc + size_t(kvh) * cap * D);
  const device uint4* vbase = (const device uint4*)(Vc + size_t(kvh) * cap * D);
  const auto ids = IDS + size_t(r) * IDS_shape[1];
  threadgroup float4 qs[G][D / 4];
  threadgroup uint4 ks[TK][KP / 8];
  threadgroup uint4 vs[TK][VEC];
  for (int j = 0; j < HS; j++) {
    const int g = int(sg) * HS + j;
    const device bfloat* qp = Q + (size_t(r) * H + kvh * G + g) * D;
    for (int i = int(lane); i < D / 4; i += 32) {
      const float s0 = SCALE[0];
      qs[g][i] = float4(s0 * float(qp[4 * i]), s0 * float(qp[4 * i + 1]), s0 * float(qp[4 * i + 2]), s0 * float(qp[4 * i + 3]));
    }
  }
  float o[HS][PER];
  float m[HS], l[HS];
  for (int j = 0; j < HS; j++) {
    for (int i = 0; i < PER; i++) o[j][i] = 0.0f;
    m[j] = -INFINITY; l[j] = 0.0f;
  }
  const int kt = int(lane) / 2, hf = int(lane) & 1;   // lanes 2k and 2k + 1 score the tile's key k, half each
  for (int base = lo; base < hi; base += TK) {
    const int cnt = metal::min(TK, hi - base);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = t; e < cnt * VEC; e += nt) {
      const int k = e / VEC, c = e - k * VEC;
      const int jj = base + k;
      const size_t row = size_t(sparse ? ids[jj] : jj) * VEC;
      ks[k][c] = kbase[row + c];
      vs[k][c] = vbase[row + c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int kk = metal::min(kt, cnt - 1);
    const threadgroup bfloat4* kr = (const threadgroup bfloat4*)(&ks[kk][0]) + hf * (HALF / 4);
    float a[HS];
    for (int j = 0; j < HS; j++) a[j] = 0.0f;
    for (int i = 0; i < HALF / 4; i++) {
      const float4 kv = float4(kr[i]);
      for (int j = 0; j < HS; j++) {
        const float4 qv = qs[int(sg) * HS + j][hf * (HALF / 4) + i];
        a[j] = fma(qv.x, kv.x, a[j]); a[j] = fma(qv.y, kv.y, a[j]);
        a[j] = fma(qv.z, kv.z, a[j]); a[j] = fma(qv.w, kv.w, a[j]);
      }
    }
    const bool live = kt < cnt;
    float e[HS];
    for (int j = 0; j < HS; j++) {
      const float aj = a[j] + simd_shuffle_xor(a[j], ushort(1));
      const float sc = live ? aj : -INFINITY;
      const float mn = metal::max(m[j], simd_max(sc));
      const float f = metal::exp(m[j] - mn);
      e[j] = (live && hf == 0) ? metal::exp(sc - mn) : 0.0f;
      l[j] = fma(l[j], f, simd_sum(e[j]));
      for (int i = 0; i < PER; i++) o[j][i] *= f;
      m[j] = mn;
    }
    for (int k = 0; k < cnt; k++) {
      const threadgroup bfloat4* vr = (const threadgroup bfloat4*)(&vs[k][lane]);
      const float4 v0 = float4(vr[0]), v1 = float4(vr[1]);
      for (int j = 0; j < HS; j++) {
        const float ek = simd_shuffle(e[j], ushort(2 * k));
        o[j][0] = fma(ek, v0.x, o[j][0]); o[j][1] = fma(ek, v0.y, o[j][1]);
        o[j][2] = fma(ek, v0.z, o[j][2]); o[j][3] = fma(ek, v0.w, o[j][3]);
        o[j][4] = fma(ek, v1.x, o[j][4]); o[j][5] = fma(ek, v1.y, o[j][5]);
        o[j][6] = fma(ek, v1.z, o[j][6]); o[j][7] = fma(ek, v1.w, o[j][7]);
      }
    }
  }
  for (int j = 0; j < HS; j++) {
    const int h = kvh * G + int(sg) * HS + j;
    const size_t at = (size_t(r) * H + h) * P + part;
    for (int i = 0; i < PER; i++) PO[at * D + int(lane) * PER + i] = o[j][i];
    if (lane == 0) { PM[at * 2] = m[j]; PM[at * 2 + 1] = l[j]; }
  }
"""


@partial(mx.compile, shapeless=True)
def _relu_sum(root: mx.array, *heads: mx.array) -> mx.array:
    """Indexer.block_scores' head sum in one kernel: ReLUs added in head order, then divided by sqrt(dims)."""

    total = mx.maximum(heads[0], 0)
    for s in heads[1:]:
        total = total + mx.maximum(s, 0)
    return total / root


def block_scores(ix: Any, query: mx.array, raw: mx.array, cache: Any, past: int) -> mx.array:
    """Indexer.block_scores with the heads in one batched fp32 matmul and the ReLU sum in one kernel, [L, blocks]."""

    if int(query.shape[1]) == 1:        # one row is a vector product, which the batched matmul sums in another order
        return ix.block_scores(query, raw, cache, past)
    blocks = (past + int(query.shape[1])) // ix.ratio
    pooled = ix.pool(raw, cache, blocks)[0].astype(mx.float32).T
    q = ix.rotated(query, past)[0].astype(mx.float32)
    root = consts.get(("root", ix.dims))
    if root is None:
        root = consts[("root", ix.dims)] = mx.array(math.sqrt(ix.dims), dtype=mx.float32)
    scores = q @ pooled                                                 # [heads, L, blocks]
    return _relu_sum(root, *(scores[h] for h in range(scores.shape[0])))


_MPP_HEADER = base.QDOT_HEADER + r"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
"""

# R19: Metal 4 mpp::tensor_ops 8:1 GQA Sparse Prefill Kernel (4 SGs, TK=32, raw bf16 Q load + fp32 scale in softmax,
# 1-pass zero PO/PM, optional fused output gate).
_GQA_MPP_PREFILL = r"""
  constexpr int G = H / KVH;           // 8
  constexpr int VEC = D / 8;           // 32 uint4s per 256-dim bf16 row
  const uint t = thread_position_in_threadgroup.x;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const int kvh = int(threadgroup_position_in_grid.x);
  const int r = int(threadgroup_position_in_grid.y);
  const int n = NK[r];
  const bool sparse = SPARSE[r] != 0;
  const size_t cap = size_t(Kc_shape[2]);
  const device uint4* kbase = (const device uint4*)(Kc + size_t(kvh) * cap * D);
  const device uint4* vbase = (const device uint4*)(Vc + size_t(kvh) * cap * D);
  const auto ids = IDS + size_t(r) * IDS_shape[1];

  threadgroup bfloat Qs[8 * D];          // 4 KB
  threadgroup bfloat KVs[TK * D];        // 16 KB (reused for K, V, and final float O store!)
  threadgroup float Sbuf[8 * TK];        // 1 KB
  threadgroup bfloat Pbuf[8 * TK];       // 0.5 KB
  threadgroup float f_old[8];
  threadgroup float l_fin[8];

  // Raw bf16 uint4 load of Q (scale applied in fp32 during softmax -> zero extra bf16 rounding!)
  for (int e = int(t); e < 8 * VEC; e += 128) {
    const int g = e / VEC, c = e - g * VEC;
    ((threadgroup uint4*)Qs)[e] = *((const device uint4*)(Q + (size_t(r) * H + kvh * G + g) * D) + c);
  }

  const float s0 = SCALE[0];
  float m_sg[2] = {-INFINITY, -INFINITY};
  float l_sg[2] = {0.0f, 0.0f};

  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tQ(Qs, dextents<int32_t, 2>(D, 8));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tKV(KVs, dextents<int32_t, 2>(D, TK));
  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(Sbuf, dextents<int32_t, 2>(TK, 8));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tP(Pbuf, dextents<int32_t, 2>(TK, 8));

  constexpr auto qk_desc = matmul2d_descriptor(8, TK, D, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<qk_desc, execution_simdgroups<4>> qk_op;

  constexpr auto pv_desc = matmul2d_descriptor(8, 32, TK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<pv_desc, execution_simdgroup> pv_op;

  auto v_slice0 = tKV.slice(int(sg) * 64, 0);
  auto cO0 = pv_op.template get_destination_cooperative_tensor<decltype(tP), decltype(v_slice0), float>();
  auto cO1 = pv_op.template get_destination_cooperative_tensor<decltype(tP), decltype(v_slice0), float>();
  const int ocap = int(cO0.get_capacity());
  short orow[32];
  for (int i = 0; i < ocap; i++) {
    auto idx = cO0.get_multidimensional_index(i);
    orow[i] = idx[1];
    cO0[i] = 0.0f;
    cO1[i] = 0.0f;
  }

  for (int base_k = 0; base_k < n; base_k += TK) {
    const int cnt = metal::min(TK, n - base_k);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = int(t); e < cnt * VEC; e += 128) {
      const int k = e / VEC, c = e - k * VEC;
      const int jj = base_k + k;
      const size_t row = size_t(sparse ? ids[jj] : jj) * VEC;
      ((threadgroup uint4*)KVs)[e] = kbase[row + c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto cS = qk_op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tKV), float>();
    qk_op.run(tQ, tKV, cS);
    cS.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool live = int(lane) < cnt;
    for (int u = 0; u < 2; u++) {
      const int h = int(sg) * 2 + u;
      const float sc = live ? (Sbuf[h * TK + int(lane)] * s0) : -INFINITY;
      const float mn = metal::max(m_sg[u], simd_max(sc));
      const float f = m_sg[u] == -INFINITY ? 0.0f : metal::exp(m_sg[u] - mn);
      const float ev = live ? metal::exp(sc - mn) : 0.0f;
      l_sg[u] = fma(l_sg[u], f, simd_sum(ev));
      m_sg[u] = mn;
      Pbuf[h * TK + int(lane)] = bfloat(ev);
      if (lane == 0) f_old[h] = f;
    }

    for (int e = int(t); e < TK * VEC; e += 128) {
      const int k = e / VEC, c = e - k * VEC;
      if (k < cnt) {
        const int jj = base_k + k;
        const size_t row = size_t(sparse ? ids[jj] : jj) * VEC;
        ((threadgroup uint4*)KVs)[e] = vbase[row + c];
      } else {
        ((threadgroup uint4*)KVs)[e] = uint4(0);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = 0; i < ocap; i++) {
      if (cO0.is_valid_element(i)) {
        const float f = f_old[orow[i]];
        cO0[i] *= f;
        cO1[i] *= f;
      }
    }
    auto v0 = tKV.slice(int(sg) * 64, 0);
    auto v1 = tKV.slice(int(sg) * 64 + 32, 0);
    pv_op.run(tP, v0, cO0);
    pv_op.run(tP, v1, cO1);
  }

  if (lane == 0) {
    l_fin[int(sg) * 2] = 1.0f / l_sg[0];
    l_fin[int(sg) * 2 + 1] = 1.0f / l_sg[1];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* Obuf = (threadgroup float*)KVs;
  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tO(Obuf, dextents<int32_t, 2>(D, 8));
  auto o0 = tO.slice(int(sg) * 64, 0);
  auto o1 = tO.slice(int(sg) * 64 + 32, 0);
  cO0.store(o0);
  cO1.store(o1);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int e = int(t); e < 8 * VEC; e += 128) {
    const int g = e / VEC, c = e - g * VEC;
    const int h = kvh * G + g;
    const float inv = l_fin[g];
    const float4 a0 = ((threadgroup float4*)(Obuf + g * D))[c * 2] * inv;
    const float4 a1 = ((threadgroup float4*)(Obuf + g * D))[c * 2 + 1] * inv;
    device bfloat4* dst = (device bfloat4*)(OUT + (size_t(r) * H + h) * D) + c * 2;
    dst[0] = bfloat4(a0);
    dst[1] = bfloat4(a1);
  }
"""

_GQA_MPP_PREFILL_GATE = _GQA_MPP_PREFILL.replace(
    "    dst[0] = bfloat4(a0);\n    dst[1] = bfloat4(a1);\n",
    "    const uint4 gr = *((const device uint4*)(GP + (size_t(r) * H + h) * D) + c);\n"
    "    const thread bfloat4* gb = (const thread bfloat4*)(&gr);\n"
    "    const float4 g0 = float4(gb[0]), g1 = float4(gb[1]);\n"
    "    dst[0] = bfloat4(\n"
    "      bfloat(float(bfloat(a0.x)) * bsig(g0.x)),\n"
    "      bfloat(float(bfloat(a0.y)) * bsig(g0.y)),\n"
    "      bfloat(float(bfloat(a0.z)) * bsig(g0.z)),\n"
    "      bfloat(float(bfloat(a0.w)) * bsig(g0.w))\n"
    "    );\n"
    "    dst[1] = bfloat4(\n"
    "      bfloat(float(bfloat(a1.x)) * bsig(g1.x)),\n"
    "      bfloat(float(bfloat(a1.y)) * bsig(g1.y)),\n"
    "      bfloat(float(bfloat(a1.z)) * bsig(g1.z)),\n"
    "      bfloat(float(bfloat(a1.w)) * bsig(g1.w))\n"
    "    );\n"
)


def heads_a_simdgroup() -> tuple[int, ...]:
    """Query heads a simdgroup scores: two on M1-M5 (measured +13.7% faster on M5 Max 8K prefill!)."""

    return (2, 1)


def _mpp_supported(heads: int, kv_heads: int, dims: int) -> bool:
    import os
    from tensorfold.kernels.qwen.flash_next.v1 import prefill_mm

    return (os.environ.get("R19_PREFILL_MPP", "1") != "0" and prefill_mm._tensor_units()
            and dims == 256 and kv_heads > 0 and heads == kv_heads * 8)


def attention_rows_mpp(q: mx.array, keys: mx.array, values: mx.array, counts: list[int], ids: mx.array | None,
                       sparse: list[bool], scale: float, *, gate: mx.array | None = None) -> mx.array:
    """Metal 4 mpp::tensor_ops 8:1 GQA sparse prefill attention (1-pass, optional fused gate [R, H*D])."""

    rows, heads, dims = q.shape
    kv_heads = int(keys.shape[1])
    if ids is None:
        ids = mx.zeros((max(rows, 8), 1), dtype=mx.int32)
    scale_arr = consts.get(("scale", scale))
    if scale_arr is None:
        scale_arr = consts[("scale", scale)] = mx.array([scale], dtype=mx.float32)
    if gate is None:
        run = base.kernel("q4_attn_mpp_prefill", _GQA_MPP_PREFILL,
                          ["Q", "Kc", "Vc", "IDS", "NK", "SPARSE", "SCALE"], ["OUT"], header=_MPP_HEADER)
        return run(inputs=[q, keys, values, ids, ints(counts), ints([int(bool(x)) for x in sparse]), scale_arr],
                   template=[("H", heads), ("KVH", kv_heads), ("D", dims), ("TK", 32)],
                   grid=(128 * kv_heads, rows, 1), threadgroup=(128, 1, 1),
                   output_shapes=[(rows, heads, dims)], output_dtypes=[mx.bfloat16])[0]
    run = base.kernel("q4_attn_mpp_prefill_gate", _GQA_MPP_PREFILL_GATE,
                      ["Q", "Kc", "Vc", "IDS", "NK", "SPARSE", "SCALE", "GP"], ["OUT"], header=_MPP_HEADER)
    return run(inputs=[q, keys, values, ids, ints(counts), ints([int(bool(x)) for x in sparse]), scale_arr, gate],
               template=[("H", heads), ("KVH", kv_heads), ("D", dims), ("TK", 32)],
               grid=(128 * kv_heads, rows, 1), threadgroup=(128, 1, 1),
               output_shapes=[(rows, heads * dims)], output_dtypes=[mx.bfloat16])[0]


def warm_prefill(*, heads: int, kv_heads: int, dims: int, scale: float) -> None:
    """Pre-compile the Metal 4 sparse prefill and fused norm kernels at load."""

    from tensorfold.kernels.qwen.flash_next.v1 import prefill_norms

    prefill_norms.warm_prefill_norms()
    if not _mpp_supported(heads, kv_heads, dims):
        return
    q = mx.zeros((1, heads, dims), dtype=mx.bfloat16)
    kv = mx.zeros((1, kv_heads, 32, dims), dtype=mx.bfloat16)
    gate = mx.zeros((1, heads * dims), dtype=mx.bfloat16)
    out = attention_rows_mpp(q, kv, kv, [16], None, [False], scale, gate=gate)
    mx.eval(out)


def gqa_supported(heads: int, kv_heads: int, dims: int) -> bool:
    """Its layouts: 256-dim heads, a KV head's query heads in one threadgroup (at most 32)."""

    return dims == 256 and kv_heads > 0 and heads % kv_heads == 0 and heads // kv_heads <= 32


def attention_rows_gqa(q: mx.array, keys: mx.array, values: mx.array, counts: list[int], ids: mx.array | None,
                       sparse: list[bool], scale: float, *, parts: int = 4) -> mx.array:
    """attention.attention_rows' result for many rows, [R, H, D] bf16; its sums run in another order."""

    rows, heads, dims = q.shape
    kv_heads = int(keys.shape[1])
    group = heads // kv_heads
    if not gqa_supported(heads, kv_heads, dims):
        raise ValueError("attention_rows_gqa: unsupported head layout")
    if ids is None:
        ids = mx.zeros((max(rows, 8), 1), dtype=mx.int32)
    scale_arr = consts.get(("scale", scale))
    if scale_arr is None:
        scale_arr = consts[("scale", scale)] = mx.array([scale], dtype=mx.float32)
    per = next(h for h in heads_a_simdgroup() if group % h == 0)
    first = base.kernel("q4_attn_gqa_parts", _ATTN_GQA_PARTS, ["Q", "Kc", "Vc", "IDS", "NK", "SPARSE", "SCALE"],
                        ["PO", "PM"])
    po, pm = first(inputs=[q, keys, values, ids, ints(counts), ints([int(bool(x)) for x in sparse]), scale_arr],
                   template=[("H", heads), ("KVH", kv_heads), ("D", dims), ("P", parts), ("TK", TK), ("HS", per)],
                   grid=(32 * (group // per) * kv_heads, rows, parts), threadgroup=(32 * (group // per), 1, 1),
                   output_shapes=[(rows, heads, parts, dims), (rows, heads, parts, 2)],
                   output_dtypes=[mx.float32, mx.float32])
    merge = base.kernel("q4_attn_merge", attention._ATTN_MERGE, ["PO", "PM"], ["OUT"])
    return merge(inputs=[po, pm], template=[("H", heads), ("D", dims), ("P", parts)],
                 grid=(dims, heads, rows), threadgroup=(dims, 1, 1),
                 output_shapes=[(rows, heads, dims)], output_dtypes=[mx.bfloat16])[0]


def through_kernels(attn: Any, keys: int) -> bool:
    """Whether a prompt chunk ending at ``keys`` attends here: a choice by its place alone, so resumes match."""

    return keys > DENSE_KEYS and keys // attn.indexer.ratio > attn.indexer.top_blocks


def selected(attn: Any, queries: mx.array, index_query: mx.array, raw: mx.array, cache: Any, past: int,
             *, gate: mx.array | None = None) -> mx.array:
    """A chunk's attention [1, L, H * D]: rows past the budget read their selected blocks and tail."""

    ix = attn.indexer
    length = queries.shape[2]
    ends = list(range(past + 1, past + length + 1))
    complete = [e // ix.ratio for e in ends]
    ids = attention.select_blocks(block_scores(ix, index_query, raw, cache, past), complete, ends, top=ix.top_blocks)
    sparse = [c > ix.top_blocks for c in complete]
    counts = [ix.ratio * (ix.top_blocks - c) + e if s else e for e, c, s in zip(ends, complete, sparse)]
    q_rows = queries[0].transpose(1, 0, 2)
    if _mpp_supported(attn.heads, attn.kv_heads, attn.dims):
        g_rows = gate[0] if gate is not None else None
        out = attention_rows_mpp(q_rows, cache.keys, cache.values, counts, ids, sparse, attn.scale, gate=g_rows)
        return out.reshape(1, length, -1)
    attend = attention_rows_gqa if gqa_supported(attn.heads, attn.kv_heads, attn.dims) else attention.attention_rows
    out = attend(q_rows, cache.keys, cache.values, counts, ids, sparse, attn.scale, parts=PARTS)
    out = out.reshape(1, length, -1)
    return out * mx.sigmoid(gate) if gate is not None else out
