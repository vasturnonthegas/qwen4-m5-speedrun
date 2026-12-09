"""Sparse attention: q/k norms and RoPE, the block selection past 2,048 keys, attention over each row's keys."""

from __future__ import annotations

import os
from typing import Sequence

import mlx.core as mx

from tensorfold.kernels.qwen.flash_next.v1.base import MAX_STREAMS, consts, ints, kernel, log2, padded, pick
from tensorfold.kernels.qwen.flash_next.v1.block_select import select_blocks  # noqa: F401 (callers read it here)

_ATTN_PREP = r"""
  // one threadgroup of HD threads per (row, head): heads [0, NQ) are queries (from the stacked projection's
  // [q | gate] pairs), [NQ, NQ + NKV) keys, then NI indexer queries (IHD dims each, after the values). RMSNorm
  // with (1 + w) in fp32, bf16 out, then RoPE on the first RD dims (non-interleaved halves), angles in fp32 at the
  // row's position.
  const int d = int(thread_position_in_threadgroup.x);
  const int head = int(threadgroup_position_in_grid.y);
  const int r = int(threadgroup_position_in_grid.z);
  const bool isq = head < NQ;
  const bool isi = head >= NQ + NKV;
  const int width = isi ? IHD : HD;
  const bool live = d < width;
  int src;
  if (isq) src = r * PW + head * 2 * HD + d;
  else if (!isi) src = r * PW + NQ * 2 * HD + (head - NQ) * HD + d;
  else src = r * PW + NQ * 2 * HD + 2 * NKV * HD + (head - NQ - NKV) * IHD + d;
  threadgroup float part[HD / 32];
  threadgroup float normed[HD];
  const float x = live ? float(P[src]) : 0.0f;
  float ss = simd_sum(x * x);
  if (thread_index_in_simdgroup == 0) part[simdgroup_index_in_threadgroup] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (int k = 0; k < width / 32; k++) total += part[k];
  const float inv = metal::rsqrt(total / float(width) + eps[0]);
  const float nw = live ? (isq ? QW[d] : (isi ? IW[d] : KW[d])) : 0.0f;
  normed[d] = float(bfloat((x * inv) * nw));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!live) return;
  float out = normed[d];
  if (d < RD) {
    const int hr = RD / 2;
    const int i = d % hr;
    // as mx.fast.rope: inv_freq = exp2(-(i / half) * log2(base)), fast cos/sin of position * inv_freq
    const float freq = metal::exp2(-(float(i) / float(hr)) * LOG2BASE[0]);
    const float angle = float(POS[r]) * freq;
    const float c = metal::fast::cos(angle), s = metal::fast::sin(angle);
    out = d < hr ? normed[d] * c - normed[d + hr] * s : normed[d - hr] * s + normed[d] * c;
  }
  if (isq) Q[(r * NQ + head) * HD + d] = bfloat(out);
  else if (isi) IQ[(r * NI + head - NQ - NKV) * IHD + d] = bfloat(out);
  else Kout[(r * NKV + head - NQ) * HD + d] = bfloat(out);
"""

_Q2_ATTN_OPT = os.environ.get("Q2_ATTN_OPT", "1") != "0"

_ATTN_PREP_KV = r"""
  // Fused attn_prep + contiguous [1, NKV, R, HD] K/V layout: eliminates k/v transpose + copy per sparse layer.
  const int d = int(thread_position_in_threadgroup.x);
  const int head = int(threadgroup_position_in_grid.y);
  const int r = int(threadgroup_position_in_grid.z);
  const int R = int(P_shape[0]);
  if (head >= NQ + NKV && head < NQ + 2 * NKV) {
    if (d < HD) {
      const int vh = head - NQ - NKV;
      Vout[(size_t(vh) * R + r) * HD + d] = P[r * PW + NQ * 2 * HD + (NKV + vh) * HD + d];
    }
    return;
  }
  const bool isq = head < NQ;
  const bool isi = head >= NQ + 2 * NKV;
  const int width = isi ? IHD : HD;
  const bool live = d < width;
  int src;
  if (isq) src = r * PW + head * 2 * HD + d;
  else if (!isi) src = r * PW + NQ * 2 * HD + (head - NQ) * HD + d;
  else src = r * PW + NQ * 2 * HD + 2 * NKV * HD + (head - NQ - 2 * NKV) * IHD + d;
  threadgroup float part[HD / 32];
  threadgroup float normed[HD];
  const float x = live ? float(P[src]) : 0.0f;
  float ss = simd_sum(x * x);
  if (thread_index_in_simdgroup == 0) part[simdgroup_index_in_threadgroup] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (int k = 0; k < width / 32; k++) total += part[k];
  const float inv = metal::rsqrt(total / float(width) + eps[0]);
  const float nw = live ? (isq ? QW[d] : (isi ? IW[d] : KW[d])) : 0.0f;
  normed[d] = float(bfloat((x * inv) * nw));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!live) return;
  float out = normed[d];
  if (d < RD) {
    const int hr = RD / 2;
    const int i = d % hr;
    const float freq = metal::exp2(-(float(i) / float(hr)) * LOG2BASE[0]);
    const float angle = float(POS[r]) * freq;
    const float c = metal::fast::cos(angle), s = metal::fast::sin(angle);
    out = d < hr ? normed[d] * c - normed[d + hr] * s : normed[d - hr] * s + normed[d] * c;
  }
  if (isq) Q[(r * NQ + head) * HD + d] = bfloat(out);
  else if (isi) IQ[(r * NI + head - NQ - 2 * NKV) * IHD + d] = bfloat(out);
  else Kout[(size_t(head - NQ) * R + r) * HD + d] = bfloat(out);
"""

_IDX_POOL = r"""
  // Threadgroup j (DI threads): block START + j's pooled indexer key: the mean of its 4 raw keys (fp32 in order,
  // bf16), RMSNorm with (1 + w) (fp32, bf16), RoPE (RD dims, non-interleaved halves) at the block's first position.
  const int d = int(thread_position_in_threadgroup.x);
  const int j = int(threadgroup_position_in_grid.y);
  const int b = START[0] + j;
  threadgroup float part[DI / 32];
  threadgroup float normed[DI];
  const device bfloat* src = RAW + size_t(4 * b) * DI + d;
  float m = float(src[0]);
  for (int k = 1; k < 4; k++) m += float(src[k * DI]);
  const float x = float(bfloat(m * 0.25f));
  float ss = simd_sum(x * x);
  if (thread_index_in_simdgroup == 0) part[simdgroup_index_in_threadgroup] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (int k = 0; k < DI / 32; k++) total += part[k];
  const float inv = metal::rsqrt(total / float(DI) + eps[0]);
  normed[d] = float(bfloat((x * inv) * W[d]));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float out = normed[d];
  if (d < RD) {
    const int hr = RD / 2;
    const int i = d % hr;
    const float freq = metal::exp2(-(float(i) / float(hr)) * LOG2BASE[0]);
    const float angle = float(4 * b) * freq;
    const float c = metal::fast::cos(angle), s = metal::fast::sin(angle);
    out = d < hr ? normed[d] * c - normed[d + hr] * s : normed[d - hr] * s + normed[d] * c;
  }
  OUT[j * DI + d] = bfloat(out);
"""

# _IDX_POOL with raw rows counted from block START's first key (a chained draft's rows sit apart from the cache)
_IDX_POOL_REL = _IDX_POOL.replace("const device bfloat* src = RAW + size_t(4 * b) * DI + d;",
                                  "const device bfloat* src = RAW + size_t(4 * j) * DI + d;")

_IDX_SCORES = r"""
  // Simdgroup s of threadgroup (x, y) scores blocks (8 x + s) BB .. + BB - 1 for rows RB y .. RB y + RB - 1, each
  // block's keys read once for those rows using vectorized bfloat4 loads when DI == 128: block b's score for row r
  // is the sum over the HI indexer heads (in order) of relu(q . pooled b) over sqrt(DI).
  const uint lane = thread_index_in_simdgroup;
  const int b0 = (int(threadgroup_position_in_grid.x) * 8 + int(simdgroup_index_in_threadgroup)) * BB;
  const int r0 = int(threadgroup_position_in_grid.y) * RB;
  const int nb = int(POOLED_shape[0]), r1 = metal::min(int(Q_shape[0]), r0 + RB);
  constexpr int PER = DI / 32;
  const float inv_sqrt = 1.0f / metal::precise::sqrt(float(DI));
  for (int b = b0; b < b0 + BB && b < nb; b++) {
    const device bfloat* pb = POOLED + size_t(b) * DI + lane * PER;
    float p[PER];
    if (PER == 4) {
      const float4 pv = float4(*(const device bfloat4*)pb);
      p[0] = pv.x; p[1] = pv.y; p[2] = pv.z; p[3] = pv.w;
    } else {
      for (int i = 0; i < PER; i++) p[i] = float(pb[i]);
    }
    for (int r = r0; r < r1; r++) {
      const int complete = COMPLETE[r];
      if (complete <= TOP || b >= complete) continue;
      float s = 0.0f;
      for (int h = 0; h < HI; h++) {
        const device bfloat* qh = Q + (r * HI + h) * DI + lane * PER;
        float dot = 0.0f;
        if (PER == 4) {
          const float4 qv = float4(*(const device bfloat4*)qh);
          dot = fma(qv.x, p[0], fma(qv.y, p[1], fma(qv.z, p[2], qv.w * p[3])));
        } else {
          for (int i = 0; i < PER; i++) dot = fma(float(qh[i]), p[i], dot);
        }
        s += metal::max(simd_sum(dot), 0.0f);
      }
      if (lane == 0) SC[size_t(r) * nb + b] = s * inv_sqrt;
    }
  }
"""
SCORE_ROWS = 8      # rows a threadgroup scores: one read of a block's keys serves them


def score_blocks(blocks: int, rows: int) -> int:
    """Blocks a simdgroup scores: 8 at 16k+ blocks, fewer below so ~256 threadgroups stay busy; one for one row."""

    return 1 if rows == 1 or blocks < 4096 else min(8, 1 << ((blocks // 2048).bit_length() - 1))

_ATTN_PARTS = r"""
  // Threadgroup (h, r, p): query head h of row r over part p of the row's key list (SPARSE[r]: the NK[r] ids
  // IDS[r]; else keys 0 .. NK[r] - 1), entries [p n / P, (p + 1) n / P); 8 simdgroups, simdgroup g taking every
  // 8th entry from the part's start, a lane D / 32 dims. fp32: scores q . k with q pre-scaled, an online softmax
  // per simdgroup, the simdgroups combined in order into the part's (max, sum, output).
  constexpr int PER = D / 32;
  const uint lane = thread_index_in_simdgroup;
  const uint g = simdgroup_index_in_threadgroup;
  const int h = int(threadgroup_position_in_grid.x);
  const int r = int(threadgroup_position_in_grid.y);
  const int part = int(threadgroup_position_in_grid.z);
  const int kvh = h / (H / KVH);
  const int n = NK[r];
  const int lo = int((long(part) * n) / P), hi = int((long(part + 1) * n) / P);
  const bool sparse = SPARSE[r] != 0;
  const size_t cap = size_t(Kc_shape[2]);
  const device bfloat* kb = Kc + size_t(kvh) * cap * D + lane * PER;
  const device bfloat* vb = Vc + size_t(kvh) * cap * D + lane * PER;
  const auto ids = IDS + size_t(r) * IDS_shape[1];      // device, or constant when MLX binds a small array so
  const device bfloat* qp = Q + (size_t(r) * H + h) * D + lane * PER;
  float q[PER], o[PER];
  for (int i = 0; i < PER; i++) { q[i] = SCALE[0] * float(qp[i]); o[i] = 0.0f; }
  float m = -INFINITY, l = 0.0f;
  for (int j = lo + int(g); j < hi; j += 8) {
    const size_t key = size_t(sparse ? ids[j] : j) * D;
    float sc = 0.0f;
    for (int i = 0; i < PER; i++) sc = fma(q[i], float(kb[key + i]), sc);
    sc = simd_sum(sc);
    const float mn = metal::max(m, sc);
    const float f = metal::exp(m - mn), e = metal::exp(sc - mn);
    l = fma(l, f, e);
    for (int i = 0; i < PER; i++) o[i] = fma(e, float(vb[key + i]), o[i] * f);
    m = mn;
  }
  threadgroup float ms[8], ls[8];
  threadgroup float tile[8][D];
  if (lane == 0) { ms[g] = m; ls[g] = l; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float top = -INFINITY;
  for (int k = 0; k < 8; k++) top = metal::max(top, ms[k]);
  const float mine = m == -INFINITY ? 0.0f : metal::exp(m - top);
  for (int i = 0; i < PER; i++) tile[g][lane * PER + i] = o[i] * mine;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const size_t at = (size_t(r) * H + h) * P + part;
  for (int d = int(thread_position_in_threadgroup.x); d < D; d += 256) {
    float acc = 0.0f;
    for (int k = 0; k < 8; k++) acc += tile[k][d];
    PO[at * D + d] = acc;
  }
  if (thread_position_in_threadgroup.x == 0) {
    float total = 0.0f;
    for (int k = 0; k < 8; k++) total += ms[k] == -INFINITY ? 0.0f : ls[k] * metal::exp(ms[k] - top);
    PM[at * 2] = top;
    PM[at * 2 + 1] = total;
  }
"""

_ATTN_MERGE = r"""
  // Threadgroup (h, r), a thread a dim: the P parts of head h of row r combined in part order.
  const int d = int(thread_position_in_threadgroup.x);
  const int h = int(threadgroup_position_in_grid.y);
  const int r = int(threadgroup_position_in_grid.z);
  const size_t at = (size_t(r) * H + h) * P;
  float top = -INFINITY;
  for (int k = 0; k < P; k++) top = metal::max(top, PM[(at + k) * 2]);
  float total = 0.0f, acc = 0.0f;
  for (int k = 0; k < P; k++) {
    const float mk = PM[(at + k) * 2];
    const float w = mk == -INFINITY ? 0.0f : metal::exp(mk - top);
    total = fma(PM[(at + k) * 2 + 1], w, total);
    acc = fma(PO[(at + k) * D + d], w, acc);
  }
  OUT[(size_t(r) * H + h) * D + d] = bfloat(acc / total);
"""

# the merge, then the output gate: bf16(bf16(merged) * sigmoid(gate)) (bf16 ops), gate from the [q | gate] pairs
_ATTN_MERGE_GATE = _ATTN_MERGE.replace(
    "  OUT[(size_t(r) * H + h) * D + d] = bfloat(acc / total);\n",
    "  const float g = float(GP[r * PW + h * 2 * D + D + d]);\n"
    "  OUT[(size_t(r) * H + h) * D + d] = bfloat(float(bfloat(acc / total)) * bsig(g));\n")

# R19: Adaptive 40-Core 8-SG K-Split GQA Decode Attention (HS=2, 256 threads/TG, 16-byte uint4 coalesced loads,
# 2x unrolled, 100% row-invariant per-row parts pr = 1 (n<=128) / 8 (n>128)!):
# - At n <= 128 (short ctx): pr=1 single-pass fused-gate _GQA_8K_1P_GATE (8*R TGs * 8 SGs = 64*R SGs, ZERO PO/PM, ZERO merge!).
# - At n > 128 (med/long ctx): pr=8 (64*R TGs * 8 SGs = 512*R SGs -> saturates all 40 M5 Max cores on cold LPDDR5X DRAM
#   with 32 keys/SG, HALF the PO/merge traffic of stock P=16, 2:1 register + L1 KV sharing, 8x wider uint4 loads!).
# - Only 32 FP32 registers/thread (HS=2 -> maximum GPU occupancy) and 8 KB TG mem.
_GQA_8K_1P = r"""
  constexpr int G = H / KVH;           // 8
  constexpr int HS = 2;                // 2 Q heads/TG -> 4 TGs/KVH -> 8*P TGs/row (64 TGs = 512 SGs at R=1, P=8!)
  constexpr int NB = G / HS;           // 4 head blocks per KV head
  constexpr int VEC = D / 8;           // 32 uint4s per 256-dim bf16 row
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint t = thread_position_in_threadgroup.x;
  const int blk = int(threadgroup_position_in_grid.x);
  const int kvh = blk / NB;
  const int h0 = kvh * G + (blk % NB) * HS;
  const int r = int(threadgroup_position_in_grid.y);
  const int n = NK[r];
  const int lo = 0, hi = n;
  const bool sparse = SPARSE[r] != 0;
  const size_t cap = size_t(Kc_shape[2]);
  const device uint4* kbase = (const device uint4*)(Kc + size_t(kvh) * cap * D) + lane;
  const device uint4* vbase = (const device uint4*)(Vc + size_t(kvh) * cap * D) + lane;
  const auto ids = IDS + size_t(r) * IDS_shape[1];

  const float s0 = SCALE[0];
  float q[HS][8], o[HS][8], m[HS], l[HS];
  for (int j = 0; j < HS; j++) {
    const int h = h0 + j;
    const uint4 qr = *((const device uint4*)(Q + (size_t(r) * H + h) * D) + lane);
    const thread bfloat4* qb = (const thread bfloat4*)(&qr);
    const float4 q0 = float4(qb[0]) * s0, q1 = float4(qb[1]) * s0;
    q[j][0] = q0.x; q[j][1] = q0.y; q[j][2] = q0.z; q[j][3] = q0.w;
    q[j][4] = q1.x; q[j][5] = q1.y; q[j][6] = q1.z; q[j][7] = q1.w;
    for (int i = 0; i < 8; i++) o[j][i] = 0.0f;
    m[j] = -INFINITY; l[j] = 0.0f;
  }

  int pos = lo + int(sg);
  for (; pos + 8 < hi; pos += 16) {
    const int id0 = sparse ? ids[pos] : pos;
    const int id1 = sparse ? ids[pos + 8] : (pos + 8);
    const uint4 kr0 = kbase[size_t(id0) * VEC];
    const uint4 kr1 = kbase[size_t(id1) * VEC];
    const uint4 vr0 = vbase[size_t(id0) * VEC];
    const uint4 vr1 = vbase[size_t(id1) * VEC];
    const thread bfloat4* kb0 = (const thread bfloat4*)(&kr0);
    const thread bfloat4* kb1 = (const thread bfloat4*)(&kr1);
    const float4 k0a = float4(kb0[0]), k0b = float4(kb0[1]);
    const float4 k1a = float4(kb1[0]), k1b = float4(kb1[1]);
    const thread bfloat4* vb0 = (const thread bfloat4*)(&vr0);
    const thread bfloat4* vb1 = (const thread bfloat4*)(&vr1);
    const float4 v0a = float4(vb0[0]), v0b = float4(vb0[1]);
    const float4 v1a = float4(vb1[0]), v1b = float4(vb1[1]);
    for (int j = 0; j < HS; j++) {
      float sc0 = fma(q[j][0], k0a.x, fma(q[j][1], k0a.y, fma(q[j][2], k0a.z, q[j][3] * k0a.w)));
      sc0 = fma(q[j][4], k0b.x, fma(q[j][5], k0b.y, fma(q[j][6], k0b.z, fma(q[j][7], k0b.w, sc0))));
      sc0 = simd_sum(sc0);
      float sc1 = fma(q[j][0], k1a.x, fma(q[j][1], k1a.y, fma(q[j][2], k1a.z, q[j][3] * k1a.w)));
      sc1 = fma(q[j][4], k1b.x, fma(q[j][5], k1b.y, fma(q[j][6], k1b.z, fma(q[j][7], k1b.w, sc1))));
      sc1 = simd_sum(sc1);
      const float mn = metal::max(m[j], metal::max(sc0, sc1));
      const float f = metal::exp(m[j] - mn), e0 = metal::exp(sc0 - mn), e1 = metal::exp(sc1 - mn);
      l[j] = fma(l[j], f, e0 + e1);
      o[j][0] = fma(e1, v1a.x, fma(e0, v0a.x, o[j][0] * f));
      o[j][1] = fma(e1, v1a.y, fma(e0, v0a.y, o[j][1] * f));
      o[j][2] = fma(e1, v1a.z, fma(e0, v0a.z, o[j][2] * f));
      o[j][3] = fma(e1, v1a.w, fma(e0, v0a.w, o[j][3] * f));
      o[j][4] = fma(e1, v1b.x, fma(e0, v0b.x, o[j][4] * f));
      o[j][5] = fma(e1, v1b.y, fma(e0, v0b.y, o[j][5] * f));
      o[j][6] = fma(e1, v1b.z, fma(e0, v0b.z, o[j][6] * f));
      o[j][7] = fma(e1, v1b.w, fma(e0, v0b.w, o[j][7] * f));
      m[j] = mn;
    }
  }
  if (pos < hi) {
    const int id0 = sparse ? ids[pos] : pos;
    const uint4 kr0 = kbase[size_t(id0) * VEC];
    const uint4 vr0 = vbase[size_t(id0) * VEC];
    const thread bfloat4* kb0 = (const thread bfloat4*)(&kr0);
    const float4 k0a = float4(kb0[0]), k0b = float4(kb0[1]);
    const thread bfloat4* vb0 = (const thread bfloat4*)(&vr0);
    const float4 v0a = float4(vb0[0]), v0b = float4(vb0[1]);
    for (int j = 0; j < HS; j++) {
      float sc0 = fma(q[j][0], k0a.x, fma(q[j][1], k0a.y, fma(q[j][2], k0a.z, q[j][3] * k0a.w)));
      sc0 = fma(q[j][4], k0b.x, fma(q[j][5], k0b.y, fma(q[j][6], k0b.z, fma(q[j][7], k0b.w, sc0))));
      sc0 = simd_sum(sc0);
      const float mn = metal::max(m[j], sc0);
      const float f = metal::exp(m[j] - mn), e0 = metal::exp(sc0 - mn);
      l[j] = fma(l[j], f, e0);
      o[j][0] = fma(e0, v0a.x, o[j][0] * f); o[j][1] = fma(e0, v0a.y, o[j][1] * f);
      o[j][2] = fma(e0, v0a.z, o[j][2] * f); o[j][3] = fma(e0, v0a.w, o[j][3] * f);
      o[j][4] = fma(e0, v0b.x, o[j][4] * f); o[j][5] = fma(e0, v0b.y, o[j][5] * f);
      o[j][6] = fma(e0, v0b.z, o[j][6] * f); o[j][7] = fma(e0, v0b.w, o[j][7] * f);
      m[j] = mn;
    }
  }

  threadgroup float ms[8][HS], ls[8][HS];
  threadgroup float tile[8][D];
  if (lane == 0) {
    for (int j = 0; j < HS; j++) { ms[sg][j] = m[j]; ls[sg][j] = l[j]; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int j = 0; j < HS; j++) {
    float top = -INFINITY;
    for (int k = 0; k < 8; k++) top = metal::max(top, ms[k][j]);
    const float mine = m[j] == -INFINITY ? 0.0f : metal::exp(m[j] - top);
    ((threadgroup float4*)tile[sg])[lane * 2]     = float4(o[j][0], o[j][1], o[j][2], o[j][3]) * mine;
    ((threadgroup float4*)tile[sg])[lane * 2 + 1] = float4(o[j][4], o[j][5], o[j][6], o[j][7]) * mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int h = h0 + j;
    float total = 0.0f;
    for (int k = 0; k < 8; k++) total += ms[k][j] == -INFINITY ? 0.0f : ls[k][j] * metal::exp(ms[k][j] - top);
    float acc = 0.0f;
    for (int k = 0; k < 8; k++) acc += tile[k][t];
    OUT[(size_t(r) * H + h) * D + t] = bfloat(acc * (1.0f / total));
    if (j + 1 < HS) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
"""

_GQA_8K_1P_GATE = _GQA_8K_1P.replace(
    "    OUT[(size_t(r) * H + h) * D + t] = bfloat(acc * (1.0f / total));\n",
    "    const float g = float(GP[size_t(r) * PW + h * 2 * D + D + t]);\n"
    "    OUT[(size_t(r) * H + h) * D + t] = bfloat(float(bfloat(acc * (1.0f / total))) * bsig(g));\n"
)

_GQA_8K_PARTS = _GQA_8K_1P.replace(
    "  const int n = NK[r];\n  const int lo = 0, hi = n;\n",
    "  const int part = int(threadgroup_position_in_grid.z);\n"
    "  const int n = NK[r];\n"
    "  const int pr = n <= 128 ? 1 : 8;\n"
    "  if (part >= pr) return;\n"
    "  const int lo = int((long(part) * n) / pr), hi = int((long(part + 1) * n) / pr);\n"
).replace(
    "    float total = 0.0f;\n"
    "    for (int k = 0; k < 8; k++) total += ms[k][j] == -INFINITY ? 0.0f : ls[k][j] * metal::exp(ms[k][j] - top);\n"
    "    float acc = 0.0f;\n"
    "    for (int k = 0; k < 8; k++) acc += tile[k][t];\n"
    "    OUT[(size_t(r) * H + h) * D + t] = bfloat(acc * (1.0f / total));\n",
    "    const size_t at = (size_t(r) * H + h) * P + part;\n"
    "    float acc = 0.0f;\n"
    "    for (int k = 0; k < 8; k++) acc += tile[k][t];\n"
    "    PO[at * D + t] = acc;\n"
    "    if (t == 0) {\n"
    "      float total = 0.0f;\n"
    "      for (int k = 0; k < 8; k++) total += ms[k][j] == -INFINITY ? 0.0f : ls[k][j] * metal::exp(ms[k][j] - top);\n"
    "      PM[at * 2] = top;\n"
    "      PM[at * 2 + 1] = total;\n"
    "    }\n"
)

_VEC_MERGE = r"""
  const uint lane = thread_index_in_simdgroup;
  const int h = int(threadgroup_position_in_grid.y);
  const int r = int(threadgroup_position_in_grid.z);
  const int n = NK[r];
  const int pr = n <= 128 ? 1 : 8;
  const size_t at = (size_t(r) * H + h) * P;
  float top = -INFINITY;
  for (int k = 0; k < pr; k++) top = metal::max(top, PM[(at + k) * 2]);
  float total = 0.0f;
  float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
  for (int k = 0; k < pr; k++) {
    const float mk = PM[(at + k) * 2];
    const float w = mk == -INFINITY ? 0.0f : metal::exp(mk - top);
    total = fma(PM[(at + k) * 2 + 1], w, total);
    const device float4* src = (const device float4*)(PO + (at + k) * D) + lane * 2;
    acc0 = fma(src[0], float4(w), acc0);
    acc1 = fma(src[1], float4(w), acc1);
  }
  const float inv = 1.0f / total;
  const float4 a0 = acc0 * inv;
  const float4 a1 = acc1 * inv;
  device bfloat4* dst = (device bfloat4*)(OUT + (size_t(r) * H + h) * D) + lane * 2;
  dst[0] = bfloat4(a0);
  dst[1] = bfloat4(a1);
"""

_VEC_MERGE_GATE = _VEC_MERGE.replace(
    "  dst[0] = bfloat4(a0);\n  dst[1] = bfloat4(a1);\n",
    "  const uint4 gr = *((const device uint4*)(GP + size_t(r) * PW + h * 2 * D + D) + lane);\n"
    "  const thread bfloat4* gb = (const thread bfloat4*)(&gr);\n"
    "  const float4 g0 = float4(gb[0]), g1 = float4(gb[1]);\n"
    "  dst[0] = bfloat4(\n"
    "    bfloat(float(bfloat(a0.x)) * bsig(g0.x)),\n"
    "    bfloat(float(bfloat(a0.y)) * bsig(g0.y)),\n"
    "    bfloat(float(bfloat(a0.z)) * bsig(g0.z)),\n"
    "    bfloat(float(bfloat(a0.w)) * bsig(g0.w))\n"
    "  );\n"
    "  dst[1] = bfloat4(\n"
    "    bfloat(float(bfloat(a1.x)) * bsig(g1.x)),\n"
    "    bfloat(float(bfloat(a1.y)) * bsig(g1.y)),\n"
    "    bfloat(float(bfloat(a1.z)) * bsig(g1.z)),\n"
    "    bfloat(float(bfloat(a1.w)) * bsig(g1.w))\n"
    "  );\n"
)


def _gqa_parts_for_counts(counts: Sequence[int]) -> int:
    m = max(counts) if counts else 1
    return 1 if m <= 128 else 8


def _gqa_2half_supported(heads: int, kv_heads: int, dims: int) -> bool:
    return dims == 256 and kv_heads > 0 and heads == kv_heads * 8


def _gqa_split_rewrite(src: str) -> str:
    swaps = [
        ("  const device uint4* vbase = (const device uint4*)(Vc + size_t(kvh) * cap * D) + lane;\n",
         "  const device uint4* vbase = (const device uint4*)(Vc + size_t(kvh) * cap * D) + lane;\n"
         "  const int split = SPLIT[0], held = int(Ks_shape[2]);\n"
         "  const device uint4* ksbase = (const device uint4*)(Ks + size_t(kvh) * held * D) + lane;\n"
         "  const device uint4* vsbase = (const device uint4*)(Vs + size_t(kvh) * held * D) + lane;\n"),
        ("    const uint4 kr0 = kbase[size_t(id0) * VEC];\n"
         "    const uint4 kr1 = kbase[size_t(id1) * VEC];\n"
         "    const uint4 vr0 = vbase[size_t(id0) * VEC];\n"
         "    const uint4 vr1 = vbase[size_t(id1) * VEC];\n",
         "    const uint4 kr0 = id0 >= split ? ksbase[size_t(id0 - split) * VEC] : kbase[size_t(id0) * VEC];\n"
         "    const uint4 kr1 = id1 >= split ? ksbase[size_t(id1 - split) * VEC] : kbase[size_t(id1) * VEC];\n"
         "    const uint4 vr0 = id0 >= split ? vsbase[size_t(id0 - split) * VEC] : vbase[size_t(id0) * VEC];\n"
         "    const uint4 vr1 = id1 >= split ? vsbase[size_t(id1 - split) * VEC] : vbase[size_t(id1) * VEC];\n"),
        ("    const uint4 kr0 = kbase[size_t(id0) * VEC];\n"
         "    const uint4 vr0 = vbase[size_t(id0) * VEC];\n",
         "    const uint4 kr0 = id0 >= split ? ksbase[size_t(id0 - split) * VEC] : kbase[size_t(id0) * VEC];\n"
         "    const uint4 vr0 = id0 >= split ? vsbase[size_t(id0 - split) * VEC] : vbase[size_t(id0) * VEC];\n"),
    ]
    for old, new in swaps:
        if src.count(old) != 1:
            raise RuntimeError(f"gqa_reg split rewrite failed at: {old!r}")
        src = src.replace(old, new)
    return src


def _gqa_multi_rewrite(src: str, streams: int) -> str:
    old = (
        "  const size_t cap = size_t(Kc_shape[2]);\n"
        "  const device uint4* kbase = (const device uint4*)(Kc + size_t(kvh) * cap * D) + lane;\n"
        "  const device uint4* vbase = (const device uint4*)(Vc + size_t(kvh) * cap * D) + lane;\n"
    )
    new = (
        "  const int sb = SROW[r];\n"
        "  const size_t cap = size_t(CAPS[sb]);\n"
        f"  const device uint4* kbase = (const device uint4*)({pick('Kc', streams, 'sb')} + size_t(kvh) * cap * D) + lane;\n"
        f"  const device uint4* vbase = (const device uint4*)({pick('Vc', streams, 'sb')} + size_t(kvh) * cap * D) + lane;\n"
    )
    if src.count(old) != 1:
        raise RuntimeError(f"gqa_reg multi rewrite failed at: {old!r}")
    return src.replace(old, new)


def _vec_merge(po: mx.array, pm: mx.array, counts_arr: mx.array, gate: mx.array | None,
               rows: int, heads: int, dims: int, parts: int) -> mx.array:
    if gate is None:
        m = kernel("q4_attn_vmerge", _VEC_MERGE, ["PO", "PM", "NK"], ["OUT"])
        return m(inputs=[po, pm, counts_arr], template=[("H", heads), ("D", dims), ("P", parts)],
                 grid=(32, heads, rows), threadgroup=(32, 1, 1),
                 output_shapes=[(rows, heads, dims)], output_dtypes=[mx.bfloat16])[0]
    m = kernel("q4_attn_vmerge_gate", _VEC_MERGE_GATE, ["PO", "PM", "NK", "GP"], ["OUT"])
    return m(inputs=[po, pm, counts_arr, gate],
             template=[("H", heads), ("D", dims), ("P", parts), ("PW", int(gate.shape[-1]))],
             grid=(32, heads, rows), threadgroup=(32, 1, 1),
             output_shapes=[(rows, heads * dims)], output_dtypes=[mx.bfloat16])[0]


def attn_prep(projected: mx.array, positions: mx.array, q_norm: mx.array, k_norm: mx.array, index_norm: mx.array,
              eps: mx.array, *, q_heads: int, kv_heads: int, head_dim: int, index_heads: int, index_dim: int,
              rotary_dim: int, base: float) -> tuple[mx.array, mx.array, mx.array]:
    """Normalize and rotate projected q/k/indexer q using int32 row positions and (1 + w) norm scales."""

    rows, width = projected.shape
    run = kernel("q4_attn_prep", _ATTN_PREP, ["P", "POS", "QW", "KW", "IW", "eps", "LOG2BASE"],
                     ["Q", "Kout", "IQ"])
    return tuple(run(inputs=[projected, padded(positions), q_norm, k_norm, index_norm, eps, log2(base)],
                        template=[("NQ", q_heads), ("NKV", kv_heads), ("HD", head_dim), ("RD", rotary_dim),
                                  ("PW", width), ("NI", index_heads), ("IHD", index_dim)],
                        grid=(head_dim, q_heads + kv_heads + index_heads, rows), threadgroup=(head_dim, 1, 1),
                        output_shapes=[(rows, q_heads, head_dim), (rows, kv_heads, head_dim),
                                       (rows, index_heads, index_dim)],
                        output_dtypes=[mx.bfloat16, mx.bfloat16, mx.bfloat16]))


def attn_prep_kv(projected: mx.array, positions: mx.array, q_norm: mx.array, k_norm: mx.array, index_norm: mx.array,
                 eps: mx.array, *, q_heads: int, kv_heads: int, head_dim: int, index_heads: int, index_dim: int,
                 rotary_dim: int, base: float) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Normalized & rotated q, contiguous [1, NKV, R, HD] k & v, and rotated indexer q."""

    rows, width = projected.shape
    run = kernel("q2_attn_prep_kv", _ATTN_PREP_KV, ["P", "POS", "QW", "KW", "IW", "eps", "LOG2BASE"],
                 ["Q", "Kout", "Vout", "IQ"])
    return tuple(run(inputs=[projected, padded(positions), q_norm, k_norm, index_norm, eps, log2(base)],
                     template=[("NQ", q_heads), ("NKV", kv_heads), ("HD", head_dim), ("RD", rotary_dim),
                               ("PW", width), ("NI", index_heads), ("IHD", index_dim)],
                     grid=(head_dim, q_heads + 2 * kv_heads + index_heads, rows), threadgroup=(head_dim, 1, 1),
                     output_shapes=[(rows, q_heads, head_dim), (1, kv_heads, rows, head_dim),
                                    (1, kv_heads, rows, head_dim), (rows, index_heads, index_dim)],
                     output_dtypes=[mx.bfloat16, mx.bfloat16, mx.bfloat16, mx.bfloat16]))

def index_pool(raw: mx.array, start: int, stop: int, norm: mx.array, eps: mx.array, *, rotary_dim: int,
               base: float, relative: bool = False) -> mx.array:
    """Pooled keys [stop - start, DI] of blocks [start, stop) from raw keys; ``relative``: raw row 0 is key 4 start."""

    dims = int(raw.shape[-1])
    if relative:
        run = kernel("q4_idx_pool_rel", _IDX_POOL_REL, ["RAW", "START", "W", "eps", "LOG2BASE"], ["OUT"])
    else:
        run = kernel("q4_idx_pool", _IDX_POOL, ["RAW", "START", "W", "eps", "LOG2BASE"], ["OUT"])
    return run(inputs=[raw, mx.array([start], dtype=mx.int32), norm, eps, log2(base)],
                  template=[("DI", dims), ("RD", rotary_dim)],
                  grid=(dims, stop - start, 1), threadgroup=(dims, 1, 1),
                  output_shapes=[(stop - start, dims)], output_dtypes=[mx.bfloat16])[0]

def index_scores(q: mx.array, pooled: mx.array, complete: Sequence[int], *, top: int) -> mx.array:
    """Block scores [R, NB] (fp32) of each row past top complete blocks, over its complete blocks only (rest unset)."""

    rows, heads, dims = q.shape
    nb = int(pooled.shape[0])
    bb = score_blocks(nb, rows)
    score = kernel("q4_idx_scores", _IDX_SCORES, ["Q", "POOLED", "COMPLETE"], ["SC"])
    return score(inputs=[q, pooled, ints(complete)],
                 template=[("HI", heads), ("DI", dims), ("TOP", top), ("BB", bb), ("RB", SCORE_ROWS)],
                 grid=(-(-nb // (8 * bb)) * 256, -(-rows // SCORE_ROWS), 1), threadgroup=(256, 1, 1),
                 output_shapes=[(rows, nb)], output_dtypes=[mx.float32])[0]


def index_select(q: mx.array, pooled: mx.array, complete: list[int], ends: list[int], *, top: int) -> mx.array:
    """Each row's top complete blocks in position order, then its unfinished tail; rows at or below top are skipped."""

    return select_blocks(index_scores(q, pooled, complete, top=top), complete, ends, top=top)


def attention_rows(q: mx.array, keys: mx.array, values: mx.array, counts: list[int], ids: mx.array | None,
                   sparse: list[bool], scale: float, *, parts: int = 16, gate: mx.array | None = None) -> mx.array:
    """Each row over its sparse ids or dense prefix, parts merged in order; ``gate``: the projected rows' gate."""

    rows, heads, dims = q.shape
    kv_heads = int(keys.shape[1])
    if ids is None:
        ids = consts.get(("no ids", rows))
        if ids is None:
            ids = consts[("no ids", rows)] = mx.zeros((max(rows, 8), 1), dtype=mx.int32)
    scale_arr = consts.get(("scale", scale))
    if scale_arr is None:
        scale_arr = consts[("scale", scale)] = mx.array([scale], dtype=mx.float32)
    if _gqa_2half_supported(heads, kv_heads, dims):
        p_grid = _gqa_parts_for_counts(counts)
        counts_arr = ints(counts)
        sparse_arr = ints([int(bool(x)) for x in sparse])
        nblk = kv_heads * 4   # HS=2 -> 4 head blocks per KV head
        if p_grid == 1:
            if gate is None:
                run = kernel("q4_attn_gqa8k_1p", _GQA_8K_1P,
                             ["Q", "Kc", "Vc", "IDS", "NK", "SPARSE", "SCALE"], ["OUT"])
                return run(inputs=[q, keys, values, ids, counts_arr, sparse_arr, scale_arr],
                           template=[("H", heads), ("KVH", kv_heads), ("D", dims)],
                           grid=(256 * nblk, rows, 1), threadgroup=(256, 1, 1),
                           output_shapes=[(rows, heads, dims)], output_dtypes=[mx.bfloat16])[0]
            run = kernel("q4_attn_gqa8k_1p_gate", _GQA_8K_1P_GATE,
                         ["Q", "Kc", "Vc", "IDS", "NK", "SPARSE", "SCALE", "GP"], ["OUT"])
            return run(inputs=[q, keys, values, ids, counts_arr, sparse_arr, scale_arr, gate],
                       template=[("H", heads), ("KVH", kv_heads), ("D", dims), ("PW", int(gate.shape[-1]))],
                       grid=(256 * nblk, rows, 1), threadgroup=(256, 1, 1),
                       output_shapes=[(rows, heads * dims)], output_dtypes=[mx.bfloat16])[0]
        first = kernel("q4_attn_gqa8k_p", _GQA_8K_PARTS,
                       ["Q", "Kc", "Vc", "IDS", "NK", "SPARSE", "SCALE"], ["PO", "PM"])
        po, pm = first(inputs=[q, keys, values, ids, counts_arr, sparse_arr, scale_arr],
                       template=[("H", heads), ("KVH", kv_heads), ("D", dims), ("P", p_grid)],
                       grid=(256 * nblk, rows, p_grid), threadgroup=(256, 1, 1),
                       output_shapes=[(rows, heads, p_grid, dims), (rows, heads, p_grid, 2)],
                       output_dtypes=[mx.float32, mx.float32])
        return _vec_merge(po, pm, counts_arr, gate, rows, heads, dims, p_grid)
    first = kernel("q4_attn_parts", _ATTN_PARTS, ["Q", "Kc", "Vc", "IDS", "NK", "SPARSE", "SCALE"], ["PO", "PM"])
    po, pm = first(inputs=[q, keys, values, ids, ints(counts),
                           ints([int(bool(x)) for x in sparse]), scale_arr],
                   template=[("H", heads), ("KVH", kv_heads), ("D", dims), ("P", parts)],
                   grid=(256 * heads, rows, parts), threadgroup=(256, 1, 1),
                   output_shapes=[(rows, heads, parts, dims), (rows, heads, parts, 2)],
                   output_dtypes=[mx.float32, mx.float32])
    return _merge(po, pm, gate, rows, heads, dims, parts)


def _split_source() -> str:
    """_ATTN_PARTS with key ids from SPLIT[0] on read from the side buffers Ks / Vs (the same arithmetic)."""

    swaps = [
        ("  const device bfloat* vb = Vc + size_t(kvh) * cap * D + lane * PER;\n",
         "  const device bfloat* vb = Vc + size_t(kvh) * cap * D + lane * PER;\n"
         "  const int split = SPLIT[0], held = int(Ks_shape[2]);\n"
         "  const device bfloat* ks = Ks + size_t(kvh) * held * D + lane * PER;\n"
         "  const device bfloat* vs = Vs + size_t(kvh) * held * D + lane * PER;\n"),
        ("    const size_t key = size_t(sparse ? ids[j] : j) * D;\n",
         "    const int id = sparse ? ids[j] : j;\n"
         "    const device bfloat* kp = id >= split ? ks + size_t(id - split) * D : kb + size_t(id) * D;\n"
         "    const device bfloat* vp = id >= split ? vs + size_t(id - split) * D : vb + size_t(id) * D;\n"),
        ("    for (int i = 0; i < PER; i++) sc = fma(q[i], float(kb[key + i]), sc);\n",
         "    for (int i = 0; i < PER; i++) sc = fma(q[i], float(kp[i]), sc);\n"),
        ("    for (int i = 0; i < PER; i++) o[i] = fma(e, float(vb[key + i]), o[i] * f);\n",
         "    for (int i = 0; i < PER; i++) o[i] = fma(e, float(vp[i]), o[i] * f);\n"),
    ]
    src = _ATTN_PARTS
    for old, new in swaps:
        if src.count(old) != 1:
            raise RuntimeError(f"attention source changed; cannot derive the split variant at: {old!r}")
        src = src.replace(old, new)
    return src


def attention_rows_split(q: mx.array, keys: mx.array, values: mx.array, side_keys: mx.array, side_values: mx.array,
                         split: int, counts: list[int], ids: mx.array | None, sparse: list[bool], scale: float, *,
                         parts: int = 16, gate: mx.array | None = None) -> mx.array:
    """``attention_rows`` with keys and values of positions ``split`` on from side buffers [1, KVH, n, D]."""

    rows, heads, dims = q.shape
    kv_heads = int(keys.shape[1])
    if ids is None:
        ids = consts.get(("no ids", rows))
        if ids is None:
            ids = consts[("no ids", rows)] = mx.zeros((max(rows, 8), 1), dtype=mx.int32)
    scale_arr = consts.get(("scale", scale))
    if scale_arr is None:
        scale_arr = consts[("scale", scale)] = mx.array([scale], dtype=mx.float32)
    if _gqa_2half_supported(heads, kv_heads, dims):
        p_grid = _gqa_parts_for_counts(counts)
        counts_arr = ints(counts)
        sparse_arr = ints([int(bool(x)) for x in sparse])
        split_arr = ints([split])
        nblk = kv_heads * 4
        if p_grid == 1:
            if gate is None:
                run = kernel("q4_attn_gqa8k_1p_split", lambda: _gqa_split_rewrite(_GQA_8K_1P),
                             ["Q", "Kc", "Vc", "Ks", "Vs", "IDS", "NK", "SPARSE", "SCALE", "SPLIT"], ["OUT"])
                return run(inputs=[q, keys, values, side_keys, side_values, ids, counts_arr, sparse_arr, scale_arr, split_arr],
                           template=[("H", heads), ("KVH", kv_heads), ("D", dims)],
                           grid=(256 * nblk, rows, 1), threadgroup=(256, 1, 1),
                           output_shapes=[(rows, heads, dims)], output_dtypes=[mx.bfloat16])[0]
            run = kernel("q4_attn_gqa8k_1p_split_gate", lambda: _gqa_split_rewrite(_GQA_8K_1P_GATE),
                         ["Q", "Kc", "Vc", "Ks", "Vs", "IDS", "NK", "SPARSE", "SCALE", "SPLIT", "GP"], ["OUT"])
            return run(inputs=[q, keys, values, side_keys, side_values, ids, counts_arr, sparse_arr, scale_arr, split_arr, gate],
                       template=[("H", heads), ("KVH", kv_heads), ("D", dims), ("PW", int(gate.shape[-1]))],
                       grid=(256 * nblk, rows, 1), threadgroup=(256, 1, 1),
                       output_shapes=[(rows, heads * dims)], output_dtypes=[mx.bfloat16])[0]
        first = kernel("q4_attn_gqa8k_p_split", lambda: _gqa_split_rewrite(_GQA_8K_PARTS),
                       ["Q", "Kc", "Vc", "Ks", "Vs", "IDS", "NK", "SPARSE", "SCALE", "SPLIT"], ["PO", "PM"])
        po, pm = first(inputs=[q, keys, values, side_keys, side_values, ids, counts_arr, sparse_arr, scale_arr, split_arr],
                       template=[("H", heads), ("KVH", kv_heads), ("D", dims), ("P", p_grid)],
                       grid=(256 * nblk, rows, p_grid), threadgroup=(256, 1, 1),
                       output_shapes=[(rows, heads, p_grid, dims), (rows, heads, p_grid, 2)],
                       output_dtypes=[mx.float32, mx.float32])
        return _vec_merge(po, pm, counts_arr, gate, rows, heads, dims, p_grid)
    first = kernel("q4_attn_parts_split", _split_source, ["Q", "Kc", "Vc", "Ks", "Vs", "IDS", "NK", "SPARSE", "SCALE",
                                                          "SPLIT"], ["PO", "PM"])
    po, pm = first(inputs=[q, keys, values, side_keys, side_values, ids, ints(counts),
                           ints([int(bool(x)) for x in sparse]), scale_arr, ints([split])],
                   template=[("H", heads), ("KVH", kv_heads), ("D", dims), ("P", parts)],
                   grid=(256 * heads, rows, parts), threadgroup=(256, 1, 1),
                   output_shapes=[(rows, heads, parts, dims), (rows, heads, parts, 2)],
                   output_dtypes=[mx.float32, mx.float32])
    return _merge(po, pm, gate, rows, heads, dims, parts)


def _merge(po: mx.array, pm: mx.array, gate: mx.array | None, rows: int, heads: int, dims: int, parts: int) -> mx.array:
    """The parts merged in order: [R, H, D], or with ``gate`` (the projected rows) gated, [R, H * D]."""

    if gate is None:
        merge = kernel("q4_attn_merge", _ATTN_MERGE, ["PO", "PM"], ["OUT"])
        return merge(inputs=[po, pm], template=[("H", heads), ("D", dims), ("P", parts)],
                     grid=(dims, heads, rows), threadgroup=(dims, 1, 1),
                     output_shapes=[(rows, heads, dims)], output_dtypes=[mx.bfloat16])[0]
    merge = kernel("q4_attn_merge_gate", _ATTN_MERGE_GATE, ["PO", "PM", "GP"], ["OUT"])
    return merge(inputs=[po, pm, gate], template=[("H", heads), ("D", dims), ("P", parts),
                                                  ("PW", int(gate.shape[-1]))],
                 grid=(dims, heads, rows), threadgroup=(dims, 1, 1),
                 output_shapes=[(rows, heads * dims)], output_dtypes=[mx.bfloat16])[0]


def _attn_source(streams: int) -> str:
    src = _ATTN_PARTS
    swaps = [
        ("  const size_t cap = size_t(Kc_shape[2]);\n"
         "  const device bfloat* kb = Kc + size_t(kvh) * cap * D + lane * PER;\n"
         "  const device bfloat* vb = Vc + size_t(kvh) * cap * D + lane * PER;\n",
         "  const int sb = SROW[r];\n"
         "  const size_t cap = size_t(CAPS[sb]);\n"
         f"  const device bfloat* kb = {pick('Kc', streams, 'sb')} + size_t(kvh) * cap * D + lane * PER;\n"
         f"  const device bfloat* vb = {pick('Vc', streams, 'sb')} + size_t(kvh) * cap * D + lane * PER;\n"),
    ]
    for old, new in swaps:
        if src.count(old) != 1:
            raise RuntimeError(f"attention source changed; cannot derive the multi-stream variant at: {old!r}")
        src = src.replace(old, new)
    return src

def attention_rows_multi(q: mx.array, keys: Sequence[mx.array], values: Sequence[mx.array], stream_of_row: Sequence[int],
                         counts: Sequence[int], ids: mx.array | None, sparse: Sequence[bool], scale: float, *,
                         parts: int = 16, gate: mx.array | None = None) -> mx.array:
    """``attention_rows`` with row r reading the cache of its stream, stream_of_row[r]."""

    rows, heads, dims = q.shape
    streams = len(keys)
    if not 1 <= streams <= MAX_STREAMS or len(values) != streams:
        raise ValueError(f"attention_rows_multi: 1-{MAX_STREAMS} streams, keys and values each")
    kv_heads = int(keys[0].shape[1])
    if ids is None:
        ids = consts.get(("no ids", rows))
        if ids is None:
            ids = consts[("no ids", rows)] = mx.zeros((max(rows, 8), 1), dtype=mx.int32)
    scale_arr = consts.get(("scale", scale))
    if scale_arr is None:
        scale_arr = consts[("scale", scale)] = mx.array([scale], dtype=mx.float32)
    caps = ints([int(k.shape[2]) for k in keys])
    if _gqa_2half_supported(heads, kv_heads, dims):
        p_grid = _gqa_parts_for_counts(counts)
        counts_arr = ints(counts)
        sparse_arr = ints([int(bool(x)) for x in sparse])
        srow_arr = ints(stream_of_row)
        nblk = kv_heads * 4
        names = (["Q"] + [f"Kc{b}" for b in range(streams)] + [f"Vc{b}" for b in range(streams)]
                 + ["IDS", "NK", "SPARSE", "SCALE", "SROW", "CAPS"])
        if p_grid == 1:
            if gate is None:
                run = kernel(f"q4_attn_gqa8k_1p_multi{streams}", lambda: _gqa_multi_rewrite(_GQA_8K_1P, streams),
                             names, ["OUT"])
                return run(inputs=[q, *keys, *values, ids, counts_arr, sparse_arr, scale_arr, srow_arr, caps],
                           template=[("H", heads), ("KVH", kv_heads), ("D", dims)],
                           grid=(256 * nblk, rows, 1), threadgroup=(256, 1, 1),
                           output_shapes=[(rows, heads, dims)], output_dtypes=[mx.bfloat16])[0]
            run = kernel(f"q4_attn_gqa8k_1p_multi{streams}_gate", lambda: _gqa_multi_rewrite(_GQA_8K_1P_GATE, streams),
                         names + ["GP"], ["OUT"])
            return run(inputs=[q, *keys, *values, ids, counts_arr, sparse_arr, scale_arr, srow_arr, caps, gate],
                       template=[("H", heads), ("KVH", kv_heads), ("D", dims), ("PW", int(gate.shape[-1]))],
                       grid=(256 * nblk, rows, 1), threadgroup=(256, 1, 1),
                       output_shapes=[(rows, heads * dims)], output_dtypes=[mx.bfloat16])[0]
        first = kernel(f"q4_attn_gqa8k_p_multi{streams}", lambda: _gqa_multi_rewrite(_GQA_8K_PARTS, streams),
                       names, ["PO", "PM"])
        po, pm = first(inputs=[q, *keys, *values, ids, counts_arr, sparse_arr, scale_arr, srow_arr, caps],
                       template=[("H", heads), ("KVH", kv_heads), ("D", dims), ("P", p_grid)],
                       grid=(256 * nblk, rows, p_grid), threadgroup=(256, 1, 1),
                       output_shapes=[(rows, heads, p_grid, dims), (rows, heads, p_grid, 2)],
                       output_dtypes=[mx.float32, mx.float32])
        return _vec_merge(po, pm, counts_arr, gate, rows, heads, dims, p_grid)
    names = (["Q"] + [f"Kc{b}" for b in range(streams)] + [f"Vc{b}" for b in range(streams)]
             + ["IDS", "NK", "SPARSE", "SCALE", "SROW", "CAPS"])
    first = kernel(f"q4_attn_parts_multi{streams}", lambda: _attn_source(streams), names, ["PO", "PM"])
    po, pm = first(inputs=[q, *keys, *values, ids, ints(counts),
                           ints([int(bool(x)) for x in sparse]),
                           scale_arr, ints(stream_of_row),
                           caps],
                   template=[("H", heads), ("KVH", kv_heads), ("D", dims), ("P", parts)],
                   grid=(256 * heads, rows, parts), threadgroup=(256, 1, 1),
                   output_shapes=[(rows, heads, parts, dims), (rows, heads, parts, 2)],
                   output_dtypes=[mx.float32, mx.float32])
    return _merge(po, pm, gate, rows, heads, dims, parts)

def _scores_source(streams: int) -> str:
    src = _IDX_SCORES
    load = ("    const device bfloat* pb = POOLED + size_t(b) * DI + lane * PER;\n"
            "    float p[PER];\n"
            "    if (PER == 4) {\n"
            "      const float4 pv = float4(*(const device bfloat4*)pb);\n"
            "      p[0] = pv.x; p[1] = pv.y; p[2] = pv.z; p[3] = pv.w;\n"
            "    } else {\n"
            "      for (int i = 0; i < PER; i++) p[i] = float(pb[i]);\n"
            "    }\n")
    rows = ("    for (int r = r0; r < r1; r++) {\n"
            "      const int complete = COMPLETE[r];\n"
            "      if (complete <= TOP || b >= complete) continue;\n")
    swaps = [
        ("  const int nb = int(POOLED_shape[0]), r1 = metal::min(int(Q_shape[0]), r0 + RB);\n",
         "  const int nb = STRIDE[0], r1 = metal::min(int(Q_shape[0]), r0 + RB);\n"),
        (load + rows,                                   # a row reads its own stream's blocks
         rows + "      const int sb = SROW[r];\n"
         f"      const device bfloat* pb = {pick('POOLED', streams, 'sb')} + size_t(b) * DI + lane * PER;\n"
         "      float p[PER];\n"
         "      if (PER == 4) {\n"
         "        const float4 pv = float4(*(const device bfloat4*)pb);\n"
         "        p[0] = pv.x; p[1] = pv.y; p[2] = pv.z; p[3] = pv.w;\n"
         "      } else {\n"
         "        for (int i = 0; i < PER; i++) p[i] = float(pb[i]);\n"
         "      }\n"),
    ]
    for old, new in swaps:
        if src.count(old) != 1:
            raise RuntimeError(f"index score source changed; cannot derive the multi-stream variant at: {old!r}")
        src = src.replace(old, new)
    return src

def index_scores_multi(q: mx.array, pooled: Sequence[mx.array], stream_of_row: Sequence[int],
                       complete: Sequence[int], *, top: int) -> mx.array:
    """``index_scores`` with row r scored against its stream's pooled blocks, stream_of_row[r]."""

    rows, heads, dims = q.shape
    streams = len(pooled)
    if not 1 <= streams <= MAX_STREAMS:
        raise ValueError(f"index_select_multi: 1-{MAX_STREAMS} streams")
    nb = max(int(p.shape[0]) for p in pooled)
    bb = score_blocks(nb, rows)
    names = ["Q"] + [f"POOLED{b}" for b in range(streams)] + ["COMPLETE", "SROW", "STRIDE"]
    score = kernel(f"q4_idx_scores_multi{streams}", lambda: _scores_source(streams), names, ["SC"])
    return score(inputs=[q, *pooled, ints(complete), ints(stream_of_row), mx.array([nb], dtype=mx.int32)],
                 template=[("HI", heads), ("DI", dims), ("TOP", top), ("BB", bb), ("RB", SCORE_ROWS)],
                 grid=(-(-nb // (8 * bb)) * 256, -(-rows // SCORE_ROWS), 1), threadgroup=(256, 1, 1),
                 output_shapes=[(rows, nb)], output_dtypes=[mx.float32])[0]


def index_select_multi(q: mx.array, pooled: Sequence[mx.array], stream_of_row: Sequence[int],
                       complete: Sequence[int], ends: Sequence[int], *, top: int) -> mx.array:
    """Score each row against its stream's pooled blocks; rows at or below top complete blocks are skipped."""

    scores = index_scores_multi(q, pooled, stream_of_row, complete, top=top)
    return select_blocks(scores, list(complete), list(ends), top=top)


def warm_decode(*, heads: int, kv_heads: int, dims: int, index_heads: int, index_dims: int, top: int, scale: float,
                width: int, norm: mx.array, eps: mx.array, rotary_dim: int, base: float) -> None:
    """Build the sparse decode kernels' variants once at load: a long request would compile each on first use."""

    outs = []
    for blocks in (4 * top + 4, 4096, 8192, 16384):           # every score_blocks variant past top blocks
        pooled = mx.zeros((blocks, index_dims), dtype=mx.bfloat16)
        for rows in (1, 2):
            q = mx.zeros((rows, index_heads, index_dims), dtype=mx.bfloat16)
            outs.append(index_select(q, pooled, [blocks] * rows, [4 * blocks + 1] * rows, top=top))
    q = mx.zeros((1, heads, dims), dtype=mx.bfloat16)
    keys = mx.zeros((1, kv_heads, 200, dims), dtype=mx.bfloat16)
    side = mx.zeros((1, kv_heads, 1, dims), dtype=mx.bfloat16)
    gate = mx.zeros((1, width), dtype=mx.bfloat16)
    for cnt in (9, 160):
        outs.append(attention_rows(q, keys, keys, [cnt], None, [False], scale, gate=gate))
        outs.append(attention_rows_split(q, keys, keys, side, side, cnt - 1, [cnt], None, [False], scale, gate=gate))
    raw = mx.zeros((8, index_dims), dtype=mx.bfloat16)
    outs.append(index_pool(raw, 1, 3, norm, eps, rotary_dim=rotary_dim, base=base, relative=True))
    if _Q2_ATTN_OPT:
        hnorm = mx.ones((dims,), dtype=mx.float32)
        inorm = norm if int(norm.shape[0]) == index_dims else mx.ones((index_dims,), dtype=mx.float32)
        for wrows in (1, 2, 6):
            p = mx.zeros((wrows, width), dtype=mx.bfloat16)
            pos = mx.arange(0, max(wrows, 8), dtype=mx.int32)
            outs.extend(attn_prep_kv(p, pos, hnorm, hnorm, inorm, eps, q_heads=heads, kv_heads=kv_heads,
                                     head_dim=dims, index_heads=index_heads, index_dim=index_dims,
                                     rotary_dim=rotary_dim, base=base))
    mx.eval(outs)
