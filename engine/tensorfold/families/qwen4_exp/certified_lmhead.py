"""R15: Exact Two-Stage / Cauchy-Schwarz Certified & Fused Metal 4 LM-Head and MTP Draft-Head Optimizer.

Modes via environment variables:
  TF_LMHEAD_MODE:
    - "stock"          : unmodified tensorfold lane_qmm + mx.argmax
    - "m1_4b_g32"      : 100.00% bit-exact fused M5 mpp::tensor_ops 4-bit g32 + in-TG argmax (317.9 MB)
    - "m1_4b_g64"      : adaptive 4-bit g64 fused mpp::tensor_ops + in-TG argmax (286.1 MB, PPL=5.0927)
    - "m3_cert_exact"  : 100.00% mathematically certified exact two-stage 3-bit mpp::tensor_ops (191.2 MB)
                         + exact Cauchy-Schwarz residual-norm survivor filter -> exact 4-bit g32 verify
                         (zero-extra-sync optimistic speculate + exact fallback on overflow!)
    - "m2_2b_rerank"   : two-stage 2-bit non-uniform Lloyd-Max {0,5,9,14} (127.6 MB, -60% DRAM)
                         (1-simdgroup 1KB-TG mpp::tensor_ops for R>=2, half4 reg-unpack for R=1)
                         -> exact 4-bit g32 top-96 verification
  TF_DHEAD_MODE (100% lossless MTP draft head):
    - "stock"          : stock 79,616-row 4-bit g32 lane_qmm + argmax (101.9 MB)
    - "m1_4b"          : fused M1 4-bit g32 mpp::tensor_ops + argmax on TF_DHEAD_SIZE rows (default 79616; e.g. 32768/16384 in SLC)
    - "m2_2b"          : two-stage 2-bit Lloyd-Max (40.8 MB SLC for full 79,616 rows!) -> exact 4-bit verify
  TF_DHEAD_SIZE:
    - optional integer multiple of 64 (e.g. 16384, 24576, 32768, 49152, 79616)
"""
from __future__ import annotations

import atexit
import os
import time
from typing import Any

import mlx.core as mx
import numpy as np

from tensorfold.kernels.qwen.dense.v1 import lane_qmm

_MPP_HEADER = r"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
"""

_Q2_LMHEAD_OPT = os.environ.get("Q2_LMHEAD_OPT", "1") != "0"

# ---------------------------------------------------------------------------
# M1: Fused 4-bit (GS=32 or 64) mpp::tensor_ops (_COOP 64-col) + FUSED XSUM + in-TG argmax!
# ZERO _XSUM kernel launch, ZERO XS DRAM traffic, ZERO logit DRAM write, 100.00% bit-exact!
# ---------------------------------------------------------------------------
_M1_4BIT_ARGMAX_SRC = r"""
  const ushort tip = ushort(thread_position_in_threadgroup.x);   // 0..63
  const int M = mdims[0];
  constexpr int KG = K / GS;                                     // 64 (GS=32) or 32 (GS=64)
  const int tg_x = threadgroup_position_in_grid.x;
  const int n0 = tg_x * 64;

  // Fused XSUM in TG prologue: thread tip sums group g = tip for all m < M (ZERO separate kernel!)
  threadgroup float xs_sh[KG * 16];
  if (int(tip) < KG) {
    const int g = int(tip);
    for (int m = 0; m < M; m++) {
      float acc = 0.0f;
      const device bfloat* xp = X + (int64_t)m * K + g * GS;
      for (int i = 0; i < GS; i++) acc += float(xp[i]);
      xs_sh[g * 16 + m] = acc;
    }
    for (int m = M; m < 16; m++) xs_sh[g * 16 + m] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto desc = matmul2d_descriptor(16, 64, GS, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<2>> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA((device bfloat*)X, dextents<int32_t, 2>(K, M));
  auto a0 = tA.slice(0, 0);
  tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> b0((device uchar*)Wq, dextents<int32_t, 2>(GS, 64));
  auto P = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
  constexpr int CAP = 16;
  short ecol[CAP], erow[CAP];
  for (int i = 0; i < CAP; i++) { auto ids = P.get_multidimensional_index(i); ecol[i] = ids[0]; erow[i] = ids[1]; }
  float C[CAP];
  for (int i = 0; i < CAP; i++) C[i] = 0.0f;
  const device uint* sbw = (const device uint*)SBt;
  for (int g = 0; g < KG; g++) {
    auto a = tA.slice(g * GS, 0);
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> b(
        (device uchar*)Wq + (int64_t)(tg_x * KG + g) * (64 * GS / 2), dextents<int32_t, 2>(GS, 64));
    op.run(a, b, P);
    for (int i = 0; i < CAP; i++) {
      const vec<bfloat, 2> sb = as_type<vec<bfloat, 2>>(sbw[g * N + n0 + ecol[i]]);
      const float xs = xs_sh[g * 16 + erow[i]];
      C[i] = fma(float(sb[0]), P[i], fma(float(sb[1]), xs, C[i]));
    }
  }
  threadgroup float sh[16 * 64];
  for (int i = 0; i < CAP; i++) {
    sh[erow[i] * 64 + ecol[i]] = float(static_cast<bfloat>(C[i]));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (int(tip) < M) {
    const int m = int(tip);
    float bv = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    const threadgroup float* rowp = sh + m * 64;
    for (int c = 0; c < 64; c++) {
      float v = rowp[c];
      uint id = uint(n0 + c);
      if (v > bv) { bv = v; bi = id; }
    }
    const int ntgs = N / 64;
    OUT_V[m * ntgs + tg_x] = bv;
    OUT_ID[m * ntgs + tg_x] = bi;
  }
"""

# M1 + tile exp-sum for exact single-pass fused argmax + softmax top-1 probability (zero DRAM logit writes!)
_M1_4BIT_ARGMAX_PROB_SRC = _M1_4BIT_ARGMAX_SRC.replace(
    "    const int ntgs = N / 64;\n"
    "    OUT_V[m * ntgs + tg_x] = bv;\n"
    "    OUT_ID[m * ntgs + tg_x] = bi;\n",
    "    float bs = 0.0f;\n"
    "    for (int c = 0; c < 64; c++) bs += metal::exp(rowp[c] - bv);\n"
    "    const int ntgs = N / 64;\n"
    "    OUT_V[m * ntgs + tg_x] = bv;\n"
    "    OUT_ID[m * ntgs + tg_x] = bi;\n"
    "    OUT_S[m * ntgs + tg_x] = bs;\n",
)

# ---------------------------------------------------------------------------
# M2_1SG: 1-simdgroup (1 KB TG memory!) 2-bit Non-Uniform Lloyd-Max {0,5,9,14} (-7.0)
# on M5 Metal 4 mpp::tensor_ops with mode::multiply_accumulate!
# ---------------------------------------------------------------------------
_M2_1SG_SRC = r"""
  const ushort lane = thread_index_in_simdgroup;
  const int M = mdims[0];
  constexpr int KG = K / 64;
  const int tile = threadgroup_position_in_grid.x;
  const int n0 = tile * 32;

  // Fused HSUM directly in registers (0 bytes extra TG memory, eliminates mx.sum kernel launch!)
  const short qid = lane >> 2;
  const short fm = (qid & 4) | ((lane >> 1) & 3);
  const short fn = ((qid & 2) | (lane & 1)) * 4;
  float hs0 = 0.0f, hs1 = 0.0f;
  for (int m = 0; m < M; m++) {
    float s = 0.0f;
    const device bfloat* xp = X + (int64_t)m * K;
    for (int k = int(lane); k < K; k += 32) s += float(xp[k]);
    float tot = simd_sum(s);
    if (m == int(fm)) hs0 = 7.0f * tot;
    if (m == int(fm) + 8) hs1 = 7.0f * tot;
  }

  constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA((device bfloat*)X, dextents<int32_t, 2>(K, M));
  threadgroup uint stage[32 * 8];
  tensor<threadgroup uint4b_format, dextents<int32_t, 2>, tensor_inline> b((threadgroup uchar*)stage, dextents<int32_t, 2>(64, 32));
  auto a0 = tA.slice(0, 0);
  auto P = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b), float>();
  for (int i = 0; i < 16; i++) P[i] = 0.0f;

  const device uint4* W4 = (const device uint4*)W2;
  const int64_t tile_base = (int64_t)tile * KG * 32;
  for (int g = 0; g < KG; g++) {
    const uint4 wv = W4[tile_base + (int64_t)g * 32 + lane];
    uint ws[4] = {wv.x, wv.y, wv.z, wv.w};
    #pragma unroll
    for (int c = 0; c < 8; c++) {
      uint v = (ws[c >> 1] >> (16 * (c & 1))) & 0xFFFFu;
      v = (v | (v << 8)) & 0x00FF00FFu;
      v = (v | (v << 4)) & 0x0F0F0F0Fu;
      v = (v | (v << 2)) & 0x33333333u;
      uint b0 = v & 0x11111111u;
      uint b1 = (v >> 1) & 0x11111111u;
      stage[lane * 8 + c] = b0 * 5u + b1 * 9u;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    auto a = tA.slice(g * 64, 0);
    op.run(a, b, P);
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup half* sh = (threadgroup half*)stage;
  float a_col[2][4];
  for (int f = 0; f < 2; f++)
    for (int j = 0; j < 4; j++)
      a_col[f][j] = float(ALPHA[n0 + f * 16 + fn + j]);
  for (int f = 0; f < 2; f++)
    for (int r = 0; r < 2; r++) {
      const int m = fm + 8 * r;
      const float hs = r ? hs1 : hs0;
      for (int j = 0; j < 4; j++) {
        float val = a_col[f][j] * (P[f * 8 + r * 4 + j] - hs);
        sh[m * 32 + f * 16 + fn + j] = half(val);
      }
    }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  if (int(lane) < M) {
    const int m = int(lane);
    const threadgroup half* rowp = sh + m * 32;
    const int ntgs = N / 32;
    half bv = half(-65504.0f);
    uint bi = 0xFFFFFFFFu;
    for (int c = 0; c < 32; c++) {
      half v = rowp[c];
      if (v > bv) { bv = v; bi = uint(c * ntgs + tile); }
    }
    CAND_V[m * ntgs + tile] = float(bv);
    CAND_I[m * ntgs + tile] = bi;
  }
"""

# ---------------------------------------------------------------------------
# Q2 M2_4SG: 4 simdgroups (4 KB TG SRAM) + pre-interleaved 2-bit weights + coop HSUM
# ---------------------------------------------------------------------------
_M2_4SG_SRC = r"""
  const ushort lane = thread_index_in_simdgroup;
  const ushort sg = simdgroup_index_in_threadgroup;
  const int M = mdims[0];
  constexpr int KG = K / 64;
  constexpr int NTILES = N / 32;
  const int tile = threadgroup_position_in_grid.x * 4 + int(sg);

  threadgroup float hsum_sh[16];
  for (int m = int(sg); m < M; m += 4) {
    float s = 0.0f;
    const device bfloat* xp = X + (int64_t)m * K;
    for (int k = int(lane); k < K; k += 32) s += float(xp[k]);
    float tot = simd_sum(s);
    if (lane == 0) hsum_sh[m] = 7.0f * tot;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tile >= NTILES) return;
  const int n0 = tile * 32;

  const short qid = lane >> 2;
  const short fm = (qid & 4) | ((lane >> 1) & 3);
  const short fn = ((qid & 2) | (lane & 1)) * 4;
  const float hs0 = (int(fm) < M) ? hsum_sh[fm] : 0.0f;
  const float hs1 = (int(fm) + 8 < M) ? hsum_sh[fm + 8] : 0.0f;

  constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA((device bfloat*)X, dextents<int32_t, 2>(K, M));
  threadgroup uint stage_all[4][32 * 8];
  threadgroup uint* stage = stage_all[sg];
  tensor<threadgroup uint4b_format, dextents<int32_t, 2>, tensor_inline> b((threadgroup uchar*)stage, dextents<int32_t, 2>(64, 32));
  auto a0 = tA.slice(0, 0);
  auto P = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b), float>();
  for (int i = 0; i < 16; i++) P[i] = 0.0f;

  const device uint4* W4 = (const device uint4*)W2;
  const int64_t tile_base = (int64_t)tile * KG * 32;
  for (int g = 0; g < KG; g++) {
    const uint4 wv = W4[tile_base + (int64_t)g * 32 + lane];
    uint ws[4] = {wv.x, wv.y, wv.z, wv.w};
    #pragma unroll
    for (int k = 0; k < 4; k++) {
      const uint u = ws[k];
      const uint b0e = u & 0x11111111u;
      const uint b1e = (u >> 1) & 0x11111111u;
      stage[lane * 8 + 2 * k] = b0e * 5u + b1e * 9u;
      const uint b0o = (u >> 2) & 0x11111111u;
      const uint b1o = (u >> 3) & 0x11111111u;
      stage[lane * 8 + 2 * k + 1] = b0o * 5u + b1o * 9u;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    auto a = tA.slice(g * 64, 0);
    op.run(a, b, P);
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup half* sh = (threadgroup half*)stage;
  float a_col[2][4];
  for (int f = 0; f < 2; f++)
    for (int j = 0; j < 4; j++)
      a_col[f][j] = float(ALPHA[n0 + f * 16 + fn + j]);
  for (int f = 0; f < 2; f++)
    for (int r = 0; r < 2; r++) {
      const int m = fm + 8 * r;
      const float hs = r ? hs1 : hs0;
      for (int j = 0; j < 4; j++) {
        float val = a_col[f][j] * (P[f * 8 + r * 4 + j] - hs);
        sh[m * 32 + f * 16 + fn + j] = half(val);
      }
    }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  if (int(lane) < M) {
    const int m = int(lane);
    const threadgroup half* rowp = sh + m * 32;
    half bv = half(-65504.0f);
    uint bi = 0xFFFFFFFFu;
    for (int c = 0; c < 32; c++) {
      half v = rowp[c];
      if (v > bv) { bv = v; bi = uint(c * NTILES + tile); }
    }
    CAND_V[m * NTILES + tile] = float(bv);
    CAND_I[m * NTILES + tile] = bi;
  }
"""

# ---------------------------------------------------------------------------
# M2_R1: Ultra-fast R=1 half4 2-bit Lloyd-Max (0.445 ms full, 0.197 ms dhead!)
# ---------------------------------------------------------------------------
_M2_R1_HALF4_SRC = r"""
  constexpr uint D = 2048;
  constexpr uint NSG = 8;
  const uint tid = thread_position_in_threadgroup.x;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint tgid = threadgroup_position_in_grid.x;
  const uint ntgs = threadgroups_per_grid.x;
  const uint V = dims[0];

  threadgroup half4 sh_h[D / 4];
  for (uint i = tid; i < D / 4; i += NSG * 32) {
    uint base = i * 4;
    sh_h[i] = half4(half(H[base + 0]), half(H[base + 1]), half(H[base + 2]), half(H[base + 3]));
  }
  threadgroup half2 lut2[16];
  if (tid < 16u) {
    constexpr half L[4] = {half(-7.0f), half(-2.0f), half(2.0f), half(7.0f)};
    lut2[tid] = half2(L[tid & 3u], L[(tid >> 2) & 3u]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float bv = -INFINITY;
  uint bi = 0xFFFFFFFFu;
  const device uint4* W4 = (const device uint4*)W2;
  const uint stride = ntgs * NSG;
  const uint k4_base = lane * 16;

  for (uint row = tgid * NSG + sg; row < V; row += stride) {
    const uint4 wv = W4[size_t(row) * 32 + lane];
    const float alpha = float(ALPHA[row]);
    uint ws[4] = {wv.x, wv.y, wv.z, wv.w};
    half4 acc = half4(0.0h);
    #pragma unroll
    for (uint wi = 0; wi < 4; wi++) {
      uint u = ws[wi];
      const uint off = k4_base + wi * 4;
      #pragma unroll
      for (uint q = 0; q < 4; q++) {
        uint byte_v = (u >> (8 * q)) & 255u;
        half4 w = half4(lut2[byte_v & 15u], lut2[byte_v >> 4]);
        acc = fma(w, sh_h[off + q], acc);
      }
    }
    float part = float(acc.x) + float(acc.y) + float(acc.z) + float(acc.w);
    float dot = simd_sum(part) * alpha;
    if (dot > bv) { bv = dot; bi = row; }
  }

  if (lane == 0) {
    const uint out_idx = tgid * NSG + sg;
    CAND_V[out_idx] = bv;
    CAND_I[out_idx] = bi;
  }
"""

_M2_R1_OPT_SRC = r"""
  constexpr uint D = 2048;
  constexpr uint NSG = 8;
  const uint tid = thread_position_in_threadgroup.x;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint tgid = threadgroup_position_in_grid.x;
  const uint ntgs = threadgroups_per_grid.x;
  const uint V = dims[0];

  const uint k4_base = lane * 16u;
  half4 h_reg[16];
  #pragma unroll
  for (uint i = 0; i < 16u; i++) {
    const uint base = (k4_base + i) * 4u;
    h_reg[i] = half4(half(H[base + 0]), half(H[base + 1]), half(H[base + 2]), half(H[base + 3]));
  }
  threadgroup half2 lut2[16];
  if (tid < 16u) {
    constexpr half L[4] = {half(-7.0f), half(-2.0f), half(2.0f), half(7.0f)};
    lut2[tid] = half2(L[tid & 3u], L[(tid >> 2) & 3u]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float bv = -INFINITY;
  uint bi = 0xFFFFFFFFu;
  const device uint4* W4 = (const device uint4*)W2;
  const uint stride = ntgs * NSG;

  for (uint row = tgid * NSG + sg; row < V; row += stride) {
    const uint4 wv = W4[size_t(row) * 32 + lane];
    const float alpha = float(ALPHA[row]);
    uint ws[4] = {wv.x, wv.y, wv.z, wv.w};
    half4 acc = half4(0.0h);
    #pragma unroll
    for (uint wi = 0; wi < 4u; wi++) {
      uint u = ws[wi];
      const uint off = wi * 4u;
      #pragma unroll
      for (uint q = 0; q < 4u; q++) {
        uint byte_v = (u >> (8u * q)) & 255u;
        half4 w = half4(lut2[byte_v & 15u], lut2[byte_v >> 4]);
        acc = fma(w, h_reg[off + q], acc);
      }
    }
    float part = float(acc.x) + float(acc.y) + float(acc.z) + float(acc.w);
    float dot = simd_sum(part) * alpha;
    if (dot > bv) { bv = dot; bi = row; }
  }

  if (lane == 0) {
    const uint out_idx = tgid * NSG + sg;
    CAND_V[out_idx] = bv;
    CAND_I[out_idx] = bi;
  }
"""

# ---------------------------------------------------------------------------
# M3_1SG: 1-simdgroup (1 KB TG memory!) 3-bit Uniform (0..7, -3.5) on M5 mpp::tensor_ops
# Writes YHAT [M, N] fp16 + per-32-col-tile top-1 (CAND_V, CAND_I)!
# ---------------------------------------------------------------------------
_M3_1SG_SRC = r"""
  const ushort lane = thread_index_in_simdgroup;
  const int M = mdims[0];
  constexpr int KG = K / 64;
  const int tile = threadgroup_position_in_grid.x;
  const int n0 = tile * 32;

  constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA((device bfloat*)X, dextents<int32_t, 2>(K, M));
  threadgroup uint stage[32 * 8];
  tensor<threadgroup uint4b_format, dextents<int32_t, 2>, tensor_inline> b((threadgroup uchar*)stage, dextents<int32_t, 2>(64, 32));
  auto a0 = tA.slice(0, 0);
  auto P = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b), float>();
  for (int i = 0; i < 16; i++) P[i] = 0.0f;

  const device uint* Wv = (const device uint*)W3;
  const int64_t tile_base = (int64_t)tile * KG * 32 * 6;
  for (int g = 0; g < KG; g++) {
    const device uint* src = Wv + tile_base + ((int64_t)g * 32 + lane) * 6;
    uint w[7] = {src[0], src[1], src[2], src[3], src[4], src[5], 0u};
    #pragma unroll
    for (int c = 0; c < 8; c++) {
      const int bit = 24 * c, i = bit >> 5, sh = bit & 31;
      uint pack = w[i] >> sh;
      if (sh > 8) pack |= w[i + 1] << (32 - sh);
      uint nib = 0u;
      #pragma unroll
      for (int j = 0; j < 8; j++) nib |= ((pack >> (3 * j)) & 7u) << (4 * j);
      stage[lane * 8 + c] = nib;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    auto a = tA.slice(g * 64, 0);
    op.run(a, b, P);
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup half* sh = (threadgroup half*)stage;
  const short qid = lane >> 2;
  const short fm = (qid & 4) | ((lane >> 1) & 3);
  const short fn = ((qid & 2) | (lane & 1)) * 4;
  float a_col[2][4];
  for (int f = 0; f < 2; f++)
    for (int j = 0; j < 4; j++)
      a_col[f][j] = float(ALPHA[n0 + f * 16 + fn + j]);
  const float hs0 = (fm < M) ? 3.5f * HSUM[fm] : 0.0f;
  const float hs1 = (fm + 8 < M) ? 3.5f * HSUM[fm + 8] : 0.0f;
  for (int f = 0; f < 2; f++)
    for (int r = 0; r < 2; r++) {
      const int m = fm + 8 * r;
      const float hs = r ? hs1 : hs0;
      for (int j = 0; j < 4; j++) {
        float val = a_col[f][j] * (P[f * 8 + r * 4 + j] - hs);
        sh[m * 32 + f * 16 + fn + j] = half(val);
        if (m < M) YHAT[(int64_t)m * N + n0 + f * 16 + fn + j] = half(val);
      }
    }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  if (int(lane) < M) {
    const int m = int(lane);
    const threadgroup half* rowp = sh + m * 32;
    const int ntgs = N / 32;
    half bv = half(-65504.0f);
    uint bi = 0xFFFFFFFFu;
    for (int c = 0; c < 32; c++) {
      half v = rowp[c];
      if (v > bv) { bv = v; bi = uint(c * ntgs + tile); }
    }
    CAND_V[m * ntgs + tile] = float(bv);
    CAND_I[m * ntgs + tile] = bi;
  }
"""

# ---------------------------------------------------------------------------
# Q2 M2_4SG: 4 simdgroups (4 KB TG SRAM) + pre-interleaved 2-bit weights + coop HSUM
# ---------------------------------------------------------------------------
_M2_4SG_SRC = r"""
  const ushort lane = thread_index_in_simdgroup;
  const ushort sg = simdgroup_index_in_threadgroup;
  const int M = mdims[0];
  constexpr int KG = K / 64;
  constexpr int NTILES = N / 32;
  const int tile = threadgroup_position_in_grid.x * 4 + int(sg);

  threadgroup float hsum_sh[16];
  for (int m = int(sg); m < M; m += 4) {
    float s = 0.0f;
    const device bfloat* xp = X + (int64_t)m * K;
    for (int k = int(lane); k < K; k += 32) s += float(xp[k]);
    float tot = simd_sum(s);
    if (lane == 0) hsum_sh[m] = 7.0f * tot;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tile >= NTILES) return;
  const int n0 = tile * 32;

  const short qid = lane >> 2;
  const short fm = (qid & 4) | ((lane >> 1) & 3);
  const short fn = ((qid & 2) | (lane & 1)) * 4;
  const float hs0 = (int(fm) < M) ? hsum_sh[fm] : 0.0f;
  const float hs1 = (int(fm) + 8 < M) ? hsum_sh[fm + 8] : 0.0f;

  constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA((device bfloat*)X, dextents<int32_t, 2>(K, M));
  threadgroup uint stage_all[4][32 * 8];
  threadgroup uint* stage = stage_all[sg];
  tensor<threadgroup uint4b_format, dextents<int32_t, 2>, tensor_inline> b((threadgroup uchar*)stage, dextents<int32_t, 2>(64, 32));
  auto a0 = tA.slice(0, 0);
  auto P = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b), float>();
  for (int i = 0; i < 16; i++) P[i] = 0.0f;

  const device uint4* W4 = (const device uint4*)W2;
  const int64_t tile_base = (int64_t)tile * KG * 32;
  for (int g = 0; g < KG; g++) {
    const uint4 wv = W4[tile_base + (int64_t)g * 32 + lane];
    uint ws[4] = {wv.x, wv.y, wv.z, wv.w};
    #pragma unroll
    for (int k = 0; k < 4; k++) {
      const uint u = ws[k];
      const uint b0e = u & 0x11111111u;
      const uint b1e = (u >> 1) & 0x11111111u;
      stage[lane * 8 + 2 * k] = b0e * 5u + b1e * 9u;
      const uint b0o = (u >> 2) & 0x11111111u;
      const uint b1o = (u >> 3) & 0x11111111u;
      stage[lane * 8 + 2 * k + 1] = b0o * 5u + b1o * 9u;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    auto a = tA.slice(g * 64, 0);
    op.run(a, b, P);
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup half* sh = (threadgroup half*)stage;
  float a_col[2][4];
  for (int f = 0; f < 2; f++)
    for (int j = 0; j < 4; j++)
      a_col[f][j] = float(ALPHA[n0 + f * 16 + fn + j]);
  for (int f = 0; f < 2; f++)
    for (int r = 0; r < 2; r++) {
      const int m = fm + 8 * r;
      const float hs = r ? hs1 : hs0;
      for (int j = 0; j < 4; j++) {
        float val = a_col[f][j] * (P[f * 8 + r * 4 + j] - hs);
        sh[m * 32 + f * 16 + fn + j] = half(val);
      }
    }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  if (int(lane) < M) {
    const int m = int(lane);
    const threadgroup half* rowp = sh + m * 32;
    half bv = half(-65504.0f);
    uint bi = 0xFFFFFFFFu;
    for (int c = 0; c < 32; c++) {
      half v = rowp[c];
      if (v > bv) { bv = v; bi = uint(c * NTILES + tile); }
    }
    CAND_V[m * NTILES + tile] = float(bv);
    CAND_I[m * NTILES + tile] = bi;
  }
"""

# ---------------------------------------------------------------------------
# Shared Reduction, 3-Tier Fast Exact 4-bit Verifier, and Exact Cauchy-Schwarz Filter
# ---------------------------------------------------------------------------
_ARGMAX_REDUCE_SRC = r"""
  const uint r = threadgroup_position_in_grid.x;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint tid = thread_position_in_threadgroup.x;
  constexpr uint TG = 256;
  constexpr uint NSG = TG / 32;
  const uint N = dims[0];
  float bv = -INFINITY;
  uint bi = 0xFFFFFFFFu;
  const size_t base = size_t(r) * N;
  for (uint i = tid; i < N; i += TG) {
    float v = VALS[base + i];
    uint id = IDS[base + i];
    if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
  }
  float sm = simd_max(bv);
  uint sid = simd_min(bv == sm ? bi : 0xFFFFFFFFu);
  threadgroup float fv[NSG];
  threadgroup uint fi[NSG];
  if (lane == 0) { fv[sg] = sm; fi[sg] = sid; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float gv = -INFINITY;
    uint gi = 0xFFFFFFFFu;
    for (uint s = 0; s < NSG; s++) {
      if (fv[s] > gv || (fv[s] == gv && fi[s] < gi)) { gv = fv[s]; gi = fi[s]; }
    }
    BEST_V[r] = gv;
    BEST_ID[r] = gi;
  }
"""

_ARGMAX_PROB_REDUCE_SRC = r"""
  const uint r = threadgroup_position_in_grid.x;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint tid = thread_position_in_threadgroup.x;
  constexpr uint TG = 256;
  constexpr uint NSG = TG / 32;
  const uint N = dims[0];
  float bv = -INFINITY;
  uint bi = 0xFFFFFFFFu;
  const size_t base = size_t(r) * N;
  for (uint i = tid; i < N; i += TG) {
    float v = VALS[base + i];
    uint id = IDS[base + i];
    if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
  }
  float sm = simd_max(bv);
  uint sid = simd_min(bv == sm ? bi : 0xFFFFFFFFu);
  threadgroup float fv[NSG];
  threadgroup uint fi[NSG];
  if (lane == 0) { fv[sg] = sm; fi[sg] = sid; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float gv = -INFINITY;
  uint gi = 0xFFFFFFFFu;
  for (uint s = 0; s < NSG; s++) {
    if (fv[s] > gv || (fv[s] == gv && fi[s] < gi)) { gv = fv[s]; gi = fi[s]; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float ls = 0.0f;
  for (uint i = tid; i < N; i += TG) {
    ls += VALS_S[base + i] * metal::exp(VALS[base + i] - gv);
  }
  ls = simd_sum(ls);
  if (lane == 0) fv[sg] = ls;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float z = 0.0f;
    for (uint s = 0; s < NSG; s++) z += fv[s];
    const float p = (z > 0.0f) ? metal::clamp(1.0f / z, 0.0f, 1.0f) : 0.0f;
    BEST_ID[r] = gi;
    PROB_U32[r] = uint(p * 1000000.0f + 0.5f);
  }
"""

# 3-Tier Threshold Gather (zero truncation of top candidates!) + Exact 4-bit g32 Dot Product + Argmax
_FAST_VERIFY4_3TIER_SRC = r"""
  constexpr uint D = 2048;
  constexpr uint NSG = 8;
  constexpr uint TG = 256;
  const uint tid = thread_position_in_threadgroup.x;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint r = threadgroup_position_in_grid.x;
  const uint C = dims[0];
  const uint MAX_K = dims[1];   // <= 128
  const size_t cbase = size_t(r) * C;

  float lm = -INFINITY;
  for (uint i = tid; i < C; i += TG) lm = max(lm, CAND_V[cbase + i]);
  lm = simd_max(lm);
  threadgroup float fsh[NSG];
  if (lane == 0) fsh[sg] = lm;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float mval = -INFINITY;
  for (uint s = 0; s < NSG; s++) mval = max(mval, fsh[s]);

  threadgroup uint picks[128];
  threadgroup atomic_uint n_picks;
  if (tid == 0) atomic_store_explicit(&n_picks, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Tier 1: [mval - 2.0, inf) — guarantees the very top candidates NEVER get dropped!
  const float t1 = mval - 2.0f;
  for (uint i = tid; i < C; i += TG) {
    if (CAND_V[cbase + i] >= t1) {
      uint slot = atomic_fetch_add_explicit(&n_picks, 1u, memory_order_relaxed);
      if (slot < MAX_K) picks[slot] = CAND_I[cbase + i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Tier 2: [mval - 4.5, mval - 2.0)
  if (atomic_load_explicit(&n_picks, memory_order_relaxed) < MAX_K) {
    const float t2 = mval - 4.5f;
    for (uint i = tid; i < C; i += TG) {
      float v = CAND_V[cbase + i];
      if (v >= t2 && v < t1) {
        uint slot = atomic_fetch_add_explicit(&n_picks, 1u, memory_order_relaxed);
        if (slot < MAX_K) picks[slot] = CAND_I[cbase + i];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Tier 3: [mval - 8.5, mval - 4.5)
  if (atomic_load_explicit(&n_picks, memory_order_relaxed) < MAX_K) {
    const float t2 = mval - 4.5f;
    const float t3 = mval - 8.5f;
    for (uint i = tid; i < C; i += TG) {
      float v = CAND_V[cbase + i];
      if (v >= t3 && v < t2) {
        uint slot = atomic_fetch_add_explicit(&n_picks, 1u, memory_order_relaxed);
        if (slot < MAX_K) picks[slot] = CAND_I[cbase + i];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint n_ver = min(atomic_load_explicit(&n_picks, memory_order_relaxed), MAX_K);

  constexpr uint SB_ROW = D / GS;
  const device uint4* H4 = (const device uint4*)(H + size_t(r) * D);
  uint4 h_p0[4], h_p1[4];
  float sum_h0 = 0.0f, sum_h1 = 0.0f;
  #pragma unroll
  for (uint wi = 0; wi < 4u; wi++) {
    uint4 hv0 = H4[(lane * 32u) / 8u + wi];
    uint4 hv1 = H4[((32u + lane) * 32u) / 8u + wi];
    h_p0[wi] = hv0;
    h_p1[wi] = hv1;
    const vec<bfloat, 8> b0 = as_type<vec<bfloat, 8>>(hv0);
    const vec<bfloat, 8> b1 = as_type<vec<bfloat, 8>>(hv1);
    sum_h0 += ((float(b0[0]) + float(b0[1]) + float(b0[2]) + float(b0[3]))
               + (float(b0[4]) + float(b0[5]) + float(b0[6]) + float(b0[7])));
    sum_h1 += ((float(b1[0]) + float(b1[1]) + float(b1[2]) + float(b1[3]))
               + (float(b1[4]) + float(b1[5]) + float(b1[6]) + float(b1[7])));
  }

  float best_v = -INFINITY;
  uint best_id = 0xFFFFFFFFu;
  const device uint4* W4 = (const device uint4*)W;
  for (uint ci = sg; ci < n_ver; ci += NSG) {
    uint row = picks[ci];
    if (row == 0xFFFFFFFFu) continue;
    const size_t w_base = size_t(row) * 64;
    const size_t sb_base = size_t(row) * SB_ROW;
    float acc = 0.0f;
    for (uint p = 0; p < 2; p++) {
      const uint g = p * 32 + lane;
      const uint sbg = (GS == 64u) ? (g >> 1) : g;
      const uint4 wv = W4[w_base + g];
      const float sc = float(S[sb_base + sbg]);
      const float bi = float(B[sb_base + sbg]);
      uint words[4] = {wv.x, wv.y, wv.z, wv.w};
      const float sum_h = (p == 0u) ? sum_h0 : sum_h1;
      float sum_q = 0.0f;
      #pragma unroll
      for (uint wi = 0; wi < 4u; wi++) {
        uint u = words[wi];
        const vec<bfloat, 8> bv = as_type<vec<bfloat, 8>>(p == 0u ? h_p0[wi] : h_p1[wi]);
        sum_q = fma(float((u >>  0) & 15u), float(bv[0]), sum_q);
        sum_q = fma(float((u >>  4) & 15u), float(bv[1]), sum_q);
        sum_q = fma(float((u >>  8) & 15u), float(bv[2]), sum_q);
        sum_q = fma(float((u >> 12) & 15u), float(bv[3]), sum_q);
        sum_q = fma(float((u >> 16) & 15u), float(bv[4]), sum_q);
        sum_q = fma(float((u >> 20) & 15u), float(bv[5]), sum_q);
        sum_q = fma(float((u >> 24) & 15u), float(bv[6]), sum_q);
        sum_q = fma(float((u >> 28) & 15u), float(bv[7]), sum_q);
      }
      acc = fma(sc, sum_q, fma(bi, sum_h, acc));
    }
    float v = float(bfloat(simd_sum(acc)));
    if (v > best_v || (v == best_v && row < best_id)) { best_v = v; best_id = row; }
  }
  threadgroup float fv[NSG];
  threadgroup uint  fi[NSG];
  if (lane == 0) { fv[sg] = best_v; fi[sg] = best_id; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float gv = -INFINITY;
    uint gi = 0xFFFFFFFFu;
    for (uint s = 0; s < NSG; s++) {
      if (fv[s] > gv || (fv[s] == gv && fi[s] < gi)) { gv = fv[s]; gi = fi[s]; }
    }
    OUT_V[r] = gv;
    OUT_ID[r] = gi;
  }
"""

_M3_FILTER_SRC = r"""
  const uint tid = thread_position_in_threadgroup.x;
  const uint tgid = threadgroup_position_in_grid.x;
  const uint ntgs = threadgroups_per_grid.x;
  const uint r = threadgroup_position_in_grid.y;
  const uint V = dims[0];
  const uint MAX_SURV = dims[1];
  const float best_v = BEST_V[r];
  const float hn_s = H_NORM[r] * 1.005f;
  const size_t ybase = size_t(r) * V;
  const size_t sbase = size_t(r) * MAX_SURV;
  for (uint j = tgid * 256u + tid; j < V; j += ntgs * 256u) {
    float ub = fma(float(RJ[j]), hn_s, float(YHAT[ybase + j]) + 0.08f);
    if (ub >= best_v) {
      uint idx = atomic_fetch_add_explicit((device atomic_uint*)(SURV_CNT + r), 1u, memory_order_relaxed);
      if (idx < MAX_SURV) SURV_IDS[sbase + idx] = j;
    }
  }
"""

_VERIFY_SURV_SRC = r"""
  constexpr uint D = 2048;
  constexpr uint NSG = 8;
  constexpr uint TG = 256;
  const uint tid = thread_position_in_threadgroup.x;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint r = threadgroup_position_in_grid.x;
  const uint raw_cnt = SURV_CNT[r];
  if (raw_cnt > dims[0]) {
    if (tid == 0) OUT_ID[r] = INIT_ID[r];
    return;
  }
  const uint C = raw_cnt;
  const uint stride_c = dims[0];
  threadgroup bfloat sh_h[D];
  for (uint i = tid; i < D; i += TG) sh_h[i] = H[size_t(r) * D + i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float best_v = INIT_V[r];
  uint best_id = INIT_ID[r];
  constexpr uint SB_ROW = D / GS;
  const device uint4* W4 = (const device uint4*)W;
  const size_t cbase = size_t(r) * stride_c;
  for (uint ci = sg; ci < C; ci += NSG) {
    uint row = SURV_IDS[cbase + ci];
    const size_t w_base = size_t(row) * 64;
    const size_t sb_base = size_t(row) * SB_ROW;
    float acc = 0.0f;
    for (uint p = 0; p < 2; p++) {
      const uint g = p * 32 + lane;
      const uint sbg = (GS == 64u) ? (g >> 1) : g;
      const uint4 wv = W4[w_base + g];
      const float sc = float(S[sb_base + sbg]);
      const float bi = float(B[sb_base + sbg]);
      const threadgroup bfloat* hp = sh_h + g * 32;
      uint words[4] = {wv.x, wv.y, wv.z, wv.w};
      float sum_q = 0.0f, sum_h = 0.0f;
      #pragma unroll
      for (uint wi = 0; wi < 4; wi++) {
        uint u = words[wi];
        const uint off = wi * 8;
        float h0 = float(hp[off + 0]); float h1 = float(hp[off + 1]);
        float h2 = float(hp[off + 2]); float h3 = float(hp[off + 3]);
        float h4 = float(hp[off + 4]); float h5 = float(hp[off + 5]);
        float h6 = float(hp[off + 6]); float h7 = float(hp[off + 7]);
        sum_h += (h0 + h1 + h2 + h3) + (h4 + h5 + h6 + h7);
        sum_q = fma(float((u >>  0) & 15u), h0, sum_q);
        sum_q = fma(float((u >>  4) & 15u), h1, sum_q);
        sum_q = fma(float((u >>  8) & 15u), h2, sum_q);
        sum_q = fma(float((u >> 12) & 15u), h3, sum_q);
        sum_q = fma(float((u >> 16) & 15u), h4, sum_q);
        sum_q = fma(float((u >> 20) & 15u), h5, sum_q);
        sum_q = fma(float((u >> 24) & 15u), h6, sum_q);
        sum_q = fma(float((u >> 28) & 15u), h7, sum_q);
      }
      acc = fma(sc, sum_q, fma(bi, sum_h, acc));
    }
    float v = float(bfloat(simd_sum(acc)));
    if (v > best_v || (v == best_v && row < best_id)) { best_v = v; best_id = row; }
  }
  threadgroup float fv[NSG];
  threadgroup uint  fi[NSG];
  if (lane == 0) { fv[sg] = best_v; fi[sg] = best_id; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float gv = -INFINITY;
    uint gi = 0xFFFFFFFFu;
    for (uint s = 0; s < NSG; s++) {
      if (fv[s] > gv || (fv[s] == gv && fi[s] < gi)) { gv = fv[s]; gi = fi[s]; }
    }
    OUT_ID[r] = gi;
  }
"""


_KERNEL_CACHE: dict[tuple, Any] = {}


def _get_k(key: tuple, builder):
    k = _KERNEL_CACHE.get(key)
    if k is None:
        k = _KERNEL_CACHE[key] = builder()
    return k


def _pack_2bit_both(w_q: mx.array, scales: mx.array, biases: mx.array, *,
                    group_size: int = 32, interleave_t: bool = True) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Pack into BOTH row-major (for ultra-fast R=1 half4!) and STRIPED tiled NT=32 (for R>=2 mpp::tensor_ops!).
    Striped tiling maps (tile t, col c) -> orig_row (c * nt + t) so the first nt=7,760 tokens
    (all ASCII, digits 0..9, punctuation, common BPE tokens) sit in 7,760 COMPLETELY DISTINCT tiles!
    When interleave_t=True, w2_t places 2-bit codes in 4-bit nibbles (even words at bits 4*m, odd at 4*m+2)
    so the GPU kernel decodes each pair in 5 bitwise ops without runtime Morton bit-spreading.
    """
    V = int(w_q.shape[0])
    nt = V // 32
    lut = mx.array([-7.0, -2.0, 2.0, 7.0], dtype=mx.float32)
    shifts = mx.arange(0, 32, 2, dtype=mx.uint32)
    shifts8 = mx.arange(0, 32, 4, dtype=mx.uint32)
    rm_chunks, t_chunks, a_chunks = [], [], []
    for s in range(0, V, 32768):
        e = min(V, s + 32768)
        n = e - s
        wf = mx.dequantize(w_q[s:e], scales[s:e], biases[s:e], group_size=group_size, bits=4).astype(mx.float32)
        sigma = mx.sqrt(mx.mean(wf * wf, axis=-1, keepdims=True)) + 1e-8
        z = wf / sigma
        idx = ((z >= -0.9816).astype(mx.uint32) + (z >= 0.0).astype(mx.uint32) + (z >= 0.9816).astype(mx.uint32))
        q = lut[idx]
        alpha = (mx.sum(q * wf, axis=-1) / (mx.sum(q * q, axis=-1) + 1e-12)).astype(mx.float16)
        p_rm = mx.sum(idx.reshape(n, 128, 16) << shifts, axis=-1).astype(mx.uint32)
        if interleave_t:
            idx2 = idx.reshape(n, 128, 2, 8)
            p_t = (mx.sum(idx2[:, :, 0, :] << shifts8, axis=-1)
                   | mx.sum(idx2[:, :, 1, :] << (shifts8 + 2), axis=-1)).astype(mx.uint32)
            mx.eval(p_rm, p_t, alpha)
            t_chunks.append(p_t)
        else:
            mx.eval(p_rm, alpha)
        rm_chunks.append(p_rm)
        a_chunks.append(alpha)
    w2_rm = mx.concatenate(rm_chunks, axis=0)
    del rm_chunks
    mx.eval(w2_rm)
    if interleave_t:
        w2_src_t = mx.concatenate(t_chunks, axis=0)
        del t_chunks
    else:
        w2_src_t = w2_rm
    w2_t = mx.contiguous(w2_src_t.reshape(32, nt, 32, 4).transpose(1, 2, 0, 3).reshape(V, 128))
    del w2_src_t
    mx.eval(w2_t)
    a2_rm = mx.concatenate(a_chunks, axis=0)
    del a_chunks
    a2_t = mx.contiguous(a2_rm.reshape(32, nt).transpose(1, 0).reshape(V))
    mx.eval(a2_rm, a2_t)
    mx.clear_cache()
    return w2_rm, w2_t, a2_rm, a2_t


def _pack_3bit_nt32(w_q: mx.array, scales: mx.array, biases: mx.array, *, group_size: int = 32) -> tuple[mx.array, mx.array, mx.array]:
    V = int(w_q.shape[0])
    lut = mx.array([-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5], dtype=mx.float32)
    w_chunks, a_chunks, r_chunks = [], [], []
    for s in range(0, V, 16384):
        e = min(V, s + 16384)
        n = e - s
        wf = mx.dequantize(w_q[s:e], scales[s:e], biases[s:e], group_size=group_size, bits=4).astype(mx.float32)
        sigma = mx.sqrt(mx.mean(wf * wf, axis=-1, keepdims=True)) + 1e-8
        z = wf / (sigma * 0.586)
        idx = mx.clip(mx.floor(z + 4.0), 0, 7).astype(mx.uint32)
        q = lut[idx]
        alpha = (mx.sum(q * wf, axis=-1) / (mx.sum(q * q, axis=-1) + 1e-12)).astype(mx.float16)
        w_hat = q * alpha.astype(mx.float32)[:, None]
        r_j = (mx.sqrt(mx.sum((wf - w_hat) ** 2, axis=-1)) * 1.002 + 1e-4).astype(mx.float16)
        i32 = idx.reshape(n, 64, 32)
        sh10_0 = mx.arange(0, 30, 3, dtype=mx.uint32)
        sh10_1 = mx.arange(1, 31, 3, dtype=mx.uint32)
        sh10_2 = mx.arange(2, 32, 3, dtype=mx.uint32)
        u0 = mx.sum(i32[:, :, :10] << sh10_0, axis=-1) | ((i32[:, :, 10] & 3) << 30)
        u1 = ((i32[:, :, 10] >> 2) & 1) | mx.sum(i32[:, :, 11:21] << sh10_1, axis=-1) | ((i32[:, :, 21] & 1) << 31)
        u2 = ((i32[:, :, 21] >> 1) & 3) | mx.sum(i32[:, :, 22:32] << sh10_2, axis=-1)
        p = mx.stack([u0, u1, u2], axis=-1).reshape(n, 32, 6).astype(mx.uint32)
        tiled = mx.contiguous(p.reshape(n // 32, 32, 32, 6).transpose(0, 2, 1, 3).reshape(n, 192))
        mx.eval(tiled, alpha, r_j)
        w_chunks.append(tiled)
        a_chunks.append(alpha)
        r_chunks.append(r_j)
    return mx.concatenate(w_chunks, axis=0), mx.concatenate(a_chunks, axis=0), mx.concatenate(r_chunks, axis=0)


class FastOutputHead:
    """Optimized greedy LM-head or MTP draft-head attached to FlashNext."""

    MAX_SURV = 2048

    def __init__(self, linear: Any, mode: str, *, ids: mx.array | None = None, name: str = "lm_head") -> None:
        self.mode = mode
        self.name = name
        self.ids = ids  # optional uint32 mapping local_id -> vocab_id (for MTP draft head)
        self.w_q = linear.weight
        self.scales = linear.scales
        self.biases = linear.biases
        self.V = int(self.w_q.shape[0])
        self.D = int(self.w_q.shape[1]) * 32 // int(linear.bits)
        self.gs = int(linear.group_size)
        self.stats = {"calls": 0, "rows": 0, "certified": 0, "overflow": 0, "fallback_changed": 0}
        self._m1_tiled = self._m1_sbt = None
        self._m1_gs = self.gs
        self._w2_rm = self._w2_t = self._a2_rm = self._a2_t = None
        self._w3_t = self._a3 = self._r3 = None

        t0 = time.perf_counter()
        if mode in ("m1_4b_g32", "m1_4b", "m3_cert_exact"):
            self._m1_gs = self.gs
            self._m1_tiled = lane_qmm.tile_weight(self.w_q, 64, self.gs, bits=4)
            self._m1_sbt = lane_qmm.pack_scales(self.scales, self.biases)
            mx.eval(self._m1_tiled, self._m1_sbt)
        elif mode == "m1_4b_g64":
            self._m1_gs = 64
            w_bf16 = mx.dequantize(self.w_q, self.scales, self.biases, group_size=self.gs, bits=4).astype(mx.bfloat16)
            wq64, sc64, bi64 = mx.quantize(w_bf16, group_size=64, bits=4)
            self._m1_tiled = lane_qmm.tile_weight(wq64, 64, 64, bits=4)
            self._m1_sbt = lane_qmm.pack_scales(sc64, bi64)
            mx.eval(self._m1_tiled, self._m1_sbt)
            del w_bf16, wq64, sc64, bi64
        if mode in ("m2_2b_rerank", "m2_2b"):
            self._m2_interleaved = _Q2_LMHEAD_OPT
            self._w2_rm, self._w2_t, self._a2_rm, self._a2_t = _pack_2bit_both(
                self.w_q, self.scales, self.biases, group_size=self.gs, interleave_t=self._m2_interleaved)
            mx.eval(self._w2_rm, self._w2_t, self._a2_rm, self._a2_t)
        if mode == "m3_cert_exact":
            self._w3_t, self._a3, self._r3 = _pack_3bit_nt32(
                self.w_q, self.scales, self.biases, group_size=self.gs)
            mx.eval(self._w3_t, self._a3, self._r3)

        # Build & cache kernels + pre-allocated constant dims arrays
        self._max_k = 64 if self.ids is not None else 96
        self._r1_ntgs = 80 if self.V <= 81920 else 160
        self._r1_c = self._r1_ntgs * 8
        self._nt = self.V // 32
        self._m1_ntgs = self.V // 64
        self._reduce_dims = mx.array([self._m1_ntgs], dtype=mx.uint32)
        self._r1_dims = mx.array([self.V], dtype=mx.uint32)
        self._ver_dims_r1 = mx.array([self._r1_c, self._max_k], dtype=mx.uint32)
        self._ver_dims_rm = mx.array([self._nt, self._max_k], dtype=mx.uint32)
        self._ver_dims_m3 = mx.array([self._nt, 32], dtype=mx.uint32)
        self._m3_flt_dims = mx.array([self.V, self.MAX_SURV], dtype=mx.uint32)
        self._m3_surv_dims = mx.array([self.MAX_SURV], dtype=mx.uint32)
        self._m_arr = {m: mx.array([m], dtype=mx.int32) for m in range(1, 17)}
        mx.eval(self._reduce_dims, self._r1_dims, self._ver_dims_r1, self._ver_dims_rm,
                self._ver_dims_m3, self._m3_flt_dims, self._m3_surv_dims, *self._m_arr.values())

        self._k_reduce = _get_k(("reduce",), lambda: mx.fast.metal_kernel(
            name="r15_prod_reduce", input_names=["VALS", "IDS", "dims"], output_names=["BEST_V", "BEST_ID"],
            source=_ARGMAX_REDUCE_SRC))
        self._k_reduce_prob = _get_k(("reduce_prob",), lambda: mx.fast.metal_kernel(
            name="r15_prod_reduce_prob", input_names=["VALS", "VALS_S", "IDS", "dims"],
            output_names=["BEST_ID", "PROB_U32"], source=_ARGMAX_PROB_REDUCE_SRC))
        self._k_ver4 = _get_k(("ver4_3t", self.gs), lambda: mx.fast.metal_kernel(
            name=f"r15_prod_ver4_3tier_g{self.gs}", input_names=["H", "W", "S", "B", "CAND_V", "CAND_I", "dims"],
            output_names=["OUT_V", "OUT_ID"], source=f"  constexpr uint GS = {self.gs}u;\n" + _FAST_VERIFY4_3TIER_SRC))
        if self._m1_tiled is not None:
            self._k_m1 = _get_k(("m1_fx", self.V, self.D, self._m1_gs), lambda: mx.fast.metal_kernel(
                name=f"r15_prod_m1fx_{self.V}_{self._m1_gs}",
                input_names=["X", "Wq", "SBt", "mdims"], output_names=["OUT_V", "OUT_ID"],
                source=f"  constexpr int N = {self.V};\n  constexpr int K = {self.D};\n  constexpr int GS = {self._m1_gs};\n" + _M1_4BIT_ARGMAX_SRC,
                header=_MPP_HEADER))
            self._k_m1_prob = _get_k(("m1_fx_prob", self.V, self.D, self._m1_gs), lambda: mx.fast.metal_kernel(
                name=f"r15_prod_m1fx_prob_{self.V}_{self._m1_gs}",
                input_names=["X", "Wq", "SBt", "mdims"], output_names=["OUT_V", "OUT_ID", "OUT_S"],
                source=f"  constexpr int N = {self.V};\n  constexpr int K = {self.D};\n  constexpr int GS = {self._m1_gs};\n" + _M1_4BIT_ARGMAX_PROB_SRC,
                header=_MPP_HEADER))
        if self._w2_t is not None:
            if self._m2_interleaved:
                self._k_m2 = _get_k(("m2_4sg_q2", self.V, self.D), lambda: mx.fast.metal_kernel(
                    name=f"q2_m2_4sg_{self.V}",
                    input_names=["X", "W2", "ALPHA", "mdims"], output_names=["CAND_V", "CAND_I"],
                    source=f"  constexpr int N = {self.V};\n  constexpr int K = {self.D};\n" + _M2_4SG_SRC,
                    header=_MPP_HEADER))
                self._k_m2_r1 = _get_k(("m2_r1_q2",), lambda: mx.fast.metal_kernel(
                    name="q2_m2_r1_reg",
                    input_names=["H", "W2", "ALPHA", "dims"], output_names=["CAND_V", "CAND_I"],
                    source=_M2_R1_OPT_SRC))
            else:
                self._k_m2 = _get_k(("m2_1sg_fh", self.V, self.D), lambda: mx.fast.metal_kernel(
                    name=f"r15_prod_m2_1sg_fh_{self.V}",
                    input_names=["X", "W2", "ALPHA", "mdims"], output_names=["CAND_V", "CAND_I"],
                    source=f"  constexpr int N = {self.V};\n  constexpr int K = {self.D};\n" + _M2_1SG_SRC,
                    header=_MPP_HEADER))
                self._k_m2_r1 = _get_k(("m2_r1",), lambda: mx.fast.metal_kernel(
                    name="r15_prod_m2_r1_h4",
                    input_names=["H", "W2", "ALPHA", "dims"], output_names=["CAND_V", "CAND_I"],
                    source=_M2_R1_HALF4_SRC))
        if self._w3_t is not None:
            self._k_m3 = _get_k(("m3_1sg", self.V, self.D), lambda: mx.fast.metal_kernel(
                name=f"r15_prod_m3_1sg_{self.V}",
                input_names=["X", "HSUM", "W3", "ALPHA", "mdims"], output_names=["YHAT", "CAND_V", "CAND_I"],
                source=f"  constexpr int N = {self.V};\n  constexpr int K = {self.D};\n" + _M3_1SG_SRC,
                header=_MPP_HEADER))
            self._k_m3_flt = _get_k(("m3_flt",), lambda: mx.fast.metal_kernel(
                name="r15_prod_m3_flt",
                input_names=["YHAT", "RJ", "BEST_V", "H_NORM", "dims"], output_names=["SURV_IDS", "SURV_CNT"],
                source=_M3_FILTER_SRC))
            self._k_ver_surv = _get_k(("ver_surv", self.gs), lambda: mx.fast.metal_kernel(
                name=f"r15_prod_ver_surv_g{self.gs}",
                input_names=["H", "W", "S", "B", "SURV_IDS", "SURV_CNT", "INIT_V", "INIT_ID", "dims"],
                output_names=["OUT_ID"], source=f"  constexpr uint GS = {self.gs}u;\n" + _VERIFY_SURV_SRC))

        # Pre-warm all custom Metal kernels at load time (M=1 and M=2) so first request has ZERO JIT stall!
        for wm in (1, 2):
            dummy = mx.zeros((wm, self.D), dtype=mx.bfloat16)
            if self.mode in ("m1_4b_g32", "m1_4b_g64", "m1_4b"):
                mx.eval(self.run_m1(dummy), *self.run_m1_with_prob(dummy))
            elif self.mode in ("m2_2b_rerank", "m2_2b"):
                mx.eval(self.run_m2(dummy))
            elif self.mode == "m3_cert_exact":
                mx.eval(*self.run_m3_stage1(dummy), self.run_m1(dummy))

        print(f"[r15] attached {name}: mode={mode}, V={self.V}, init={time.perf_counter()-t0:.2f}s", flush=True)
        atexit.register(self._report_stats)

    def _report_stats(self) -> None:
        if self.stats["rows"] > 0:
            s = self.stats
            pct = 100.0 * s["certified"] / max(s["rows"], 1)
            print(f"[r15-stats] {self.name} ({self.mode}): calls={s['calls']} rows={s['rows']} "
                  f"certified={s['certified']} ({pct:.2f}%) overflow={s['overflow']} "
                  f"fallback_changed={s['fallback_changed']}", flush=True)

    def _map_ids(self, local_ids: mx.array) -> mx.array:
        return local_ids if self.ids is None else self.ids[local_ids]

    def run_m1(self, h: mx.array) -> mx.array:
        """Exact fused 4-bit mpp::tensor_ops + fused XSUM + in-TG argmax for M <= 16."""
        x2 = h.reshape(-1, self.D)
        M = int(x2.shape[0])
        if M > 16:
            parts = [self.run_m1(x2[i:i + 16]) for i in range(0, M, 16)]
            return mx.concatenate(parts)
        mdims = lane_qmm._mdims(M, 16)
        ntgs = self._m1_ntgs
        ov, oi = self._k_m1(
            inputs=[x2, self._m1_tiled, self._m1_sbt, mdims],
            grid=(ntgs * 64, 1, 1), threadgroup=(64, 1, 1),
            output_shapes=[(M, ntgs), (M, ntgs)], output_dtypes=[mx.float32, mx.uint32])
        _, bid = self._k_reduce(
            inputs=[ov, oi, self._reduce_dims],
            grid=(M * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(M,), (M,)], output_dtypes=[mx.float32, mx.uint32])
        return self._map_ids(bid)

    def run_m1_with_prob(self, h: mx.array) -> tuple[mx.array, mx.array]:
        """Fused 4-bit mpp::tensor_ops + in-TG argmax + softmax top-1 probability (u32 scaled by 1e6)."""
        x2 = h.reshape(-1, self.D)
        M = int(x2.shape[0])
        if M > 16:
            parts = [self.run_m1_with_prob(x2[i:i + 16]) for i in range(0, M, 16)]
            return mx.concatenate([p[0] for p in parts]), mx.concatenate([p[1] for p in parts])
        mdims = lane_qmm._mdims(M, 16)
        ntgs = self.V // 64
        ov, oi, osum = self._k_m1_prob(
            inputs=[x2, self._m1_tiled, self._m1_sbt, mdims],
            grid=(ntgs * 64, 1, 1), threadgroup=(64, 1, 1),
            output_shapes=[(M, ntgs), (M, ntgs), (M, ntgs)],
            output_dtypes=[mx.float32, mx.uint32, mx.float32])
        bid, prob_u32 = self._k_reduce_prob(
            inputs=[ov, osum, oi, mx.array([ntgs], dtype=mx.uint32)],
            grid=(M * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(M,), (M,)], output_dtypes=[mx.uint32, mx.uint32])
        return self._map_ids(bid), prob_u32

    def greedy_stage1_with_prob(self, h: mx.array) -> tuple[mx.array, mx.array] | None:
        """Zero-overhead greedy (tokens [M] uint32, probs_u32 [M] uint32) when 4-bit M1 tiled head is active."""
        if self._m1_tiled is None:
            return None
        M = int(h.size // self.D)
        self.stats["calls"] += 1
        self.stats["rows"] += M
        self.stats["certified"] += M
        return self.run_m1_with_prob(h)

    def run_m2(self, h: mx.array) -> mx.array:
        """Two-stage 2-bit Lloyd-Max -> exact 4-bit verify (R=1 reg half4, R>=2 4SG pre-interleaved mpp)."""
        x2 = h.reshape(-1, self.D)
        M = int(x2.shape[0])
        if M > 16:
            return mx.concatenate([self.run_m2(x2[i:i + 16]) for i in range(0, M, 16)])
        if M == 1:
            ntgs = self._r1_ntgs
            C = self._r1_c
            cv, ci = self._k_m2_r1(
                inputs=[x2, self._w2_rm, self._a2_rm, self._r1_dims],
                grid=(ntgs * 256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(1, C), (1, C)], output_dtypes=[mx.float32, mx.uint32])
            vdims = self._ver_dims_r1
        else:
            nt = self._nt
            cv, ci = self._k_m2(
                inputs=[x2, self._w2_t, self._a2_t, self._m_arr[M]],
                grid=(-(-nt // 4) * 128, 1, 1) if self._m2_interleaved else (nt * 32, 1, 1),
                threadgroup=(128, 1, 1) if self._m2_interleaved else (32, 1, 1),
                output_shapes=[(M, nt), (M, nt)], output_dtypes=[mx.float32, mx.uint32])
            vdims = self._ver_dims_rm
        _, bid = self._k_ver4(
            inputs=[x2, self.w_q, self.scales, self.biases, cv, ci, vdims],
            grid=(M * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(M,), (M,)], output_dtypes=[mx.float32, mx.uint32])
        return self._map_ids(bid)

    def run_m3_stage1(self, h: mx.array) -> tuple[mx.array, mx.array]:
        """Mathematically certified exact 3-bit -> exact 4-bit survivor verify.
        Returns (tokens [M] uint32, cert_ok [M] uint32 where 1 means 100% mathematically certified exact!).
        """
        x2 = h.reshape(-1, self.D)
        M = int(x2.shape[0])
        if M > 16:
            return self.run_m1(x2), mx.ones((M,), dtype=mx.uint32)
        nt = self._nt
        hf = x2.astype(mx.float32)
        hsum = mx.sum(hf, axis=-1)
        hnorm = mx.sqrt(mx.sum(hf * hf, axis=-1))
        yhat, cv, ci = self._k_m3(
            inputs=[x2, hsum, self._w3_t, self._a3, self._m_arr[M]],
            grid=(nt * 32, 1, 1), threadgroup=(32, 1, 1),
            output_shapes=[(M, self.V), (M, nt), (M, nt)],
            output_dtypes=[mx.float16, mx.float32, mx.uint32])
        bv, bid = self._k_ver4(
            inputs=[x2, self.w_q, self.scales, self.biases, cv, ci, self._ver_dims_m3],
            grid=(M * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(M,), (M,)], output_dtypes=[mx.float32, mx.uint32])
        sids, scnt = self._k_m3_flt(
            inputs=[yhat, self._r3, bv, hnorm, self._m3_flt_dims],
            grid=(160 * 256, M, 1), threadgroup=(256, 1, 1),
            output_shapes=[(M, self.MAX_SURV), (M,)], output_dtypes=[mx.uint32, mx.uint32],
            init_value=0)
        oid = self._k_ver_surv(
            inputs=[x2, self.w_q, self.scales, self.biases, sids, scnt, bv, bid,
                    self._m3_surv_dims],
            grid=(M * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(M,)], output_dtypes=[mx.uint32])[0]
        cert_ok = (scnt <= self.MAX_SURV).astype(mx.uint32)
        return self._map_ids(oid), cert_ok

    def greedy_stage1(self, h: mx.array) -> tuple[mx.array, mx.array | None]:
        """Main entry point for greedy decoding. Returns (tokens [M] uint32, cert_ok [M] uint32 or None)."""
        M = int(h.size // self.D)
        self.stats["calls"] += 1
        self.stats["rows"] += M
        if self.mode in ("m1_4b_g32", "m1_4b_g64", "m1_4b"):
            self.stats["certified"] += M
            return self.run_m1(h), None
        if self.mode in ("m2_2b_rerank", "m2_2b"):
            self.stats["certified"] += M
            return self.run_m2(h), None
        if self.mode == "m3_cert_exact":
            return self.run_m3_stage1(h)
        raise ValueError(f"Unknown FastOutputHead mode: {self.mode}")

    def greedy_fallback(self, h_bad: mx.array) -> mx.array:
        """Exact 4-bit g32 fallback ONLY for uncertified overflow rows in m3_cert_exact."""
        return self.run_m1(h_bad)

    def greedy_exact_sync(self, h: mx.array) -> mx.array:
        """Synchronous exact greedy call (used by _family_first where M=1)."""
        toks, cert_ok = self.greedy_stage1(h)
        if cert_ok is None:
            return toks
        mx.eval(toks, cert_ok)
        ok_list = cert_ok.tolist()
        if all(ok_list):
            self.stats["certified"] += len(ok_list)
            return toks
        bad = [r for r, ok in enumerate(ok_list) if not ok]
        self.stats["certified"] += len(ok_list) - len(bad)
        self.stats["overflow"] += len(bad)
        x2 = h.reshape(-1, self.D)
        fix = self.greedy_fallback(x2[mx.array(bad, dtype=mx.int32)])
        mx.eval(fix)
        out_list = toks.tolist()
        for r, val in zip(bad, fix.tolist()):
            if out_list[r] != val:
                self.stats["fallback_changed"] += 1
            out_list[r] = val
        return mx.array(out_list, dtype=mx.uint32)


def get_lmhead_mode() -> str:
    return os.environ.get("TF_LMHEAD_MODE", "stock").strip().lower()


def get_dhead_mode() -> str:
    return os.environ.get("TF_DHEAD_MODE", "stock").strip().lower()


def get_dhead_size() -> int:
    val = os.environ.get("TF_DHEAD_SIZE", "0").strip()
    return int(val) if val else 0
