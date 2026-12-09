"""Gated DeltaNet after its input projection: the conv, the delta-rule scan and the gated norm, rows in order.

R07 optimizations:
- Eliminates speculative GDN state write amplification (writes only final row or committed checkpoint).
- Eliminates held(R)=ceil(R/8)*8 503 MB buffer bloat.
- Fuses lazy rollback replay rows (PR) directly into the next step's register loop (0 rollback kernel launches).
- Uses coalesced float4 / half4 / bfloat4 state loads & stores, with optional FP16/BF16 recurrent state storage
  (FP32 register accumulation, per-row rounding for 100% bit-exact row invariance).
- Optional split-head TG kernel (SPLIT=4 -> 128 TGs on 40-core M5 Max).
"""

from __future__ import annotations

import os
from typing import Sequence

import mlx.core as mx

from tensorfold.kernels.qwen.flash_next.v1.base import MAX_STREAMS, consts, count, ints, kernel, pick

# ---------------------------------------------------------------------------
# Original stock kernels (kept for R07_GDN_OPT=0 A/B comparison)
# ---------------------------------------------------------------------------
_GDN_STEP = r"""
  const uint t = thread_position_in_threadgroup.x;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const int hv = int(threadgroup_position_in_grid.x);
  const int hk = hv / (NV / NK);
  const int R = rows[0];
  constexpr int C = 2 * NK * DK + NV * DV;
  constexpr int PW = C + NV * DV + 2 * NV;
  constexpr int RPS = DV / 32;
  threadgroup float qs[DK], ks[DK], vs[DV], ys[DV];
  threadgroup float red[2][32];
  threadgroup float gates[2];
  int c = -1;
  if (int(t) < DK) c = hk * DK + int(t);
  else if (int(t) < 2 * DK) c = NK * DK + hk * DK + int(t) - DK;
  else if (int(t) < 2 * DK + DV) c = 2 * NK * DK + hv * DV + int(t) - 2 * DK;
  const bool writes_qk = (hv % (NV / NK)) == 0;
  float state[RPS][4];
  for (int j = 0; j < RPS; j++)
    for (int i = 0; i < 4; i++)
      state[j][i] = HAS_STATE ? SIN[(size_t(hv) * DV + sg * RPS + j) * DK + lane * 4 + i] : 0.0f;
  for (int r = 0; r < R; r++) {
    if (c >= 0) {
      float conv = 0.0f;
      for (int tap = 0; tap < TAPS; tap++) {
        const int at = r + tap;
        const float xv = at < TAPS - 1 ? float(CS[at * C + c]) : float(P[(at - (TAPS - 1)) * PW + c]);
        conv = fma(float(CW[c * TAPS + tap]), xv, conv);
      }
      const float act = bsilu(conv);
      if (int(t) < DK) qs[t] = act;
      else if (int(t) < 2 * DK) ks[int(t) - DK] = act;
      else vs[int(t) - 2 * DK] = act;
      if (c < 2 * NK * DK ? writes_qk : true) {
        for (int j = 0; j < TAPS - 1; j++) {
          const int at = r + 1 + j;
          CSO[(r * (TAPS - 1) + j) * C + c] = at < TAPS - 1 ? CS[at * C + c] : P[(at - (TAPS - 1)) * PW + c];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 2) {
      threadgroup float* x = sg == 0 ? qs : ks;
      float ss = 0.0f;
      for (int i = 0; i < DK / 32; i++) {
        const float v = x[lane * (DK / 32) + i];
        ss = fma(v, v, ss);
      }
      ss = simd_sum(ss);
      const float inv = metal::rsqrt(ss + 1e-6f) * (sg == 0 ? metal::rsqrt(float(DK)) : 1.0f);
      for (int i = 0; i < DK / 32; i++) x[lane * (DK / 32) + i] *= inv;
    } else if (sg == 2 && lane == 0) {
      const float b = float(P[r * PW + C + NV * DV + hv]);
      const float a = float(P[r * PW + C + NV * DV + NV + hv]);
      gates[0] = metal::exp(-metal::exp(float(ALOG[hv])) * fsoftplus(a + float(DT[hv])));
      gates[1] = bsig(b);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float g = gates[0], beta = gates[1];
    float kk[4], qq[4];
    for (int i = 0; i < 4; i++) { kk[i] = ks[lane * 4 + i]; qq[i] = qs[lane * 4 + i]; }
    for (int j = 0; j < RPS; j++) {
      const int dv = int(sg) * RPS + j;
      float kv = 0.0f;
      for (int i = 0; i < 4; i++) {
        state[j][i] = state[j][i] * g;
        kv += state[j][i] * kk[i];
      }
      kv = simd_sum(kv);
      const float delta = (vs[dv] - kv) * beta;
      float out = 0.0f;
      for (int i = 0; i < 4; i++) {
        state[j][i] = state[j][i] + kk[i] * delta;
        out += state[j][i] * qq[i];
      }
      out = simd_sum(out);
      if (lane == 0) ys[dv] = float(bfloat(out));
      for (int i = 0; i < 4; i++) SO[((size_t(r) * NV + hv) * DV + dv) * DK + lane * 4 + i] = state[j][i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      float ss = 0.0f;
      for (int i = 0; i < DV / 32; i++) { const float v = ys[lane * (DV / 32) + i]; ss = fma(v, v, ss); }
      ss = simd_sum(ss);
      if (lane == 0) red[0][0] = metal::rsqrt(ss / float(DV) + eps[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(t) < DV) {
      const float y = float(bfloat(float(NW[t]) * float(bfloat(ys[t] * red[0][0]))));
      const float z = float(P[r * PW + C + hv * DV + int(t)]);
      OUT[r * NV * DV + hv * DV + int(t)] = bfloat(y * fsig(z));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
"""

_GDN_PIPE = r"""
  const uint t = thread_position_in_threadgroup.x;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const int hv = int(threadgroup_position_in_grid.x);
  const int hk = hv / (NV / NK);
  const int R = rows[0];
  constexpr int C = 2 * NK * DK + NV * DV;
  constexpr int PW = C + NV * DV + 2 * NV;
  constexpr int RPS = DV / 32;
  threadgroup float qs[PIPE][DK], ks[PIPE][DK], vs[PIPE][DV], ys[PIPE][DV];
  threadgroup float red[PIPE];
  threadgroup float gates[PIPE][2];
  int c = -1;
  if (int(t) < DK) c = hk * DK + int(t);
  else if (int(t) < 2 * DK) c = NK * DK + hk * DK + int(t) - DK;
  else if (int(t) < 2 * DK + DV) c = 2 * NK * DK + hv * DV + int(t) - 2 * DK;
  const bool writes_qk = (hv % (NV / NK)) == 0;
  for (int r = 0; r < R; r++) {
    if (c >= 0) {
      float conv = 0.0f;
      for (int tap = 0; tap < TAPS; tap++) {
        const int at = r + tap;
        const float xv = at < TAPS - 1 ? float(CS[at * C + c]) : float(P[(at - (TAPS - 1)) * PW + c]);
        conv = fma(float(CW[c * TAPS + tap]), xv, conv);
      }
      const float act = bsilu(conv);
      if (int(t) < DK) qs[r][t] = act;
      else if (int(t) < 2 * DK) ks[r][int(t) - DK] = act;
      else vs[r][int(t) - 2 * DK] = act;
      if (c < 2 * NK * DK ? writes_qk : true) {
        for (int j = 0; j < TAPS - 1; j++) {
          const int at = r + 1 + j;
          CSO[(r * (TAPS - 1) + j) * C + c] = at < TAPS - 1 ? CS[at * C + c] : P[(at - (TAPS - 1)) * PW + c];
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (int(sg) < 2 * R) {
    const int r = int(sg) / 2;
    const bool isq = int(sg) % 2 == 0;
    threadgroup float* x = isq ? qs[r] : ks[r];
    float ss = 0.0f;
    for (int i = 0; i < DK / 32; i++) {
      const float v = x[lane * (DK / 32) + i];
      ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    const float inv = metal::rsqrt(ss + 1e-6f) * (isq ? metal::rsqrt(float(DK)) : 1.0f);
    for (int i = 0; i < DK / 32; i++) x[lane * (DK / 32) + i] *= inv;
  } else if (int(sg) < 3 * R && lane == 0) {
    const int r = int(sg) - 2 * R;
    const float b = float(P[r * PW + C + NV * DV + hv]);
    const float a = float(P[r * PW + C + NV * DV + NV + hv]);
    gates[r][0] = metal::exp(-metal::exp(float(ALOG[hv])) * fsoftplus(a + float(DT[hv])));
    gates[r][1] = bsig(b);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float state[RPS][4];
  for (int j = 0; j < RPS; j++)
    for (int i = 0; i < 4; i++)
      state[j][i] = HAS_STATE ? SIN[(size_t(hv) * DV + sg * RPS + j) * DK + lane * 4 + i] : 0.0f;
  for (int r = 0; r < R; r++) {
    const float g = gates[r][0], beta = gates[r][1];
    float kk[4], qq[4];
    for (int i = 0; i < 4; i++) { kk[i] = ks[r][lane * 4 + i]; qq[i] = qs[r][lane * 4 + i]; }
    for (int j = 0; j < RPS; j++) {
      const int dv = int(sg) * RPS + j;
      float kv = 0.0f;
      for (int i = 0; i < 4; i++) {
        state[j][i] = state[j][i] * g;
        kv += state[j][i] * kk[i];
      }
      kv = simd_sum(kv);
      const float delta = (vs[r][dv] - kv) * beta;
      float out = 0.0f;
      for (int i = 0; i < 4; i++) {
        state[j][i] = state[j][i] + kk[i] * delta;
        out += state[j][i] * qq[i];
      }
      out = simd_sum(out);
      if (lane == 0) ys[r][dv] = float(bfloat(out));
      for (int i = 0; i < 4; i++) SO[((size_t(r) * NV + hv) * DV + dv) * DK + lane * 4 + i] = state[j][i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (int(sg) < R) {
    float ss = 0.0f;
    for (int i = 0; i < DV / 32; i++) { const float v = ys[sg][lane * (DV / 32) + i]; ss = fma(v, v, ss); }
    ss = simd_sum(ss);
    if (lane == 0) red[sg] = metal::rsqrt(ss / float(DV) + eps[0]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (int(t) < DV) {
    for (int r = 0; r < R; r++) {
      const float y = float(bfloat(float(NW[t]) * float(bfloat(ys[r][t] * red[r]))));
      const float z = float(P[r * PW + C + hv * DV + int(t)]);
      OUT[r * NV * DV + hv * DV + int(t)] = bfloat(y * fsig(z));
    }
  }
"""

# ---------------------------------------------------------------------------
# R07 Optimized GDN Kernels (float4/half4/bfloat4, single-state write, fused replay)
# WRITE_MODE: 0 = no state write (checkpoint deferred), 1 = write final row (TOTAL-1), 2 = write after replay (PR-1)
# STATE_FMT:  0 = fp32, 1 = fp16 (per-row rounded), 2 = bf16 (per-row rounded)
# ---------------------------------------------------------------------------
_GDN_PIPE_OPT = r"""
  const uint t = thread_position_in_threadgroup.x;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const int hv = int(threadgroup_position_in_grid.x);
  const int hk = hv / (NV / NK);
  const int PR = dims[0];
  const int R = dims[1];
  const int TOTAL = PR + R;
  constexpr int C = 2 * NK * DK + NV * DV;
  constexpr int PW = C + NV * DV + 2 * NV;
  constexpr int RPS = DV / 32;
  threadgroup float qs[PIPE][DK], ks[PIPE][DK], vs[PIPE][DV], ys[PIPE][DV];
  threadgroup float red[PIPE];
  threadgroup float gates[PIPE][2];

  int c = -1;
  if (int(t) < DK) c = hk * DK + int(t);
  else if (int(t) < 2 * DK) c = NK * DK + hk * DK + int(t) - DK;
  else if (int(t) < 2 * DK + DV) c = 2 * NK * DK + hv * DV + int(t) - 2 * DK;
  const bool writes_qk = (hv % (NV / NK)) == 0;

  for (int r = 0; r < TOTAL; r++) {
    if (c >= 0) {
      float conv = 0.0f;
      for (int tap = 0; tap < TAPS; tap++) {
        const int at = r + tap;
        const float xv = at < TAPS - 1 ? float(CS[at * C + c]) : float(P[(at - (TAPS - 1)) * PW + c]);
        conv = fma(float(CW[c * TAPS + tap]), xv, conv);
      }
      const float act = bsilu(conv);
      if (int(t) < DK) qs[r][t] = act;
      else if (int(t) < 2 * DK) ks[r][int(t) - DK] = act;
      else vs[r][int(t) - 2 * DK] = act;
      if (r >= PR && (c < 2 * NK * DK ? writes_qk : true)) {
        const int lr = r - PR;
        for (int j = 0; j < TAPS - 1; j++) {
          const int at = r + 1 + j;
          CSO[(lr * (TAPS - 1) + j) * C + c] = at < TAPS - 1 ? CS[at * C + c] : P[(at - (TAPS - 1)) * PW + c];
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (int(sg) < 2 * TOTAL) {
    const int r = int(sg) / 2;
    const bool isq = int(sg) % 2 == 0;
    threadgroup float* x = isq ? qs[r] : ks[r];
    float ss = 0.0f;
    for (int i = 0; i < DK / 32; i++) {
      const float v = x[lane * (DK / 32) + i];
      ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    const float inv = metal::rsqrt(ss + 1e-6f) * (isq ? metal::rsqrt(float(DK)) : 1.0f);
    for (int i = 0; i < DK / 32; i++) x[lane * (DK / 32) + i] *= inv;
  } else if (int(sg) < 3 * TOTAL && lane == 0) {
    const int r = int(sg) - 2 * TOTAL;
    const float b = float(P[r * PW + C + NV * DV + hv]);
    const float a = float(P[r * PW + C + NV * DV + NV + hv]);
    gates[r][0] = metal::exp(-metal::exp(float(ALOG[hv])) * fsoftplus(a + float(DT[hv])));
    gates[r][1] = bsig(b);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float4 state[RPS];
  const size_t sbase = (size_t(hv) * DV + sg * RPS) * (DK / 4) + lane;
  if (HAS_STATE) {
    for (int j = 0; j < RPS; j++) {
      const size_t off = sbase + size_t(j) * (DK / 4);
      if (STATE_FMT == 0) state[j] = ((const device float4*)SIN)[off];
      else if (STATE_FMT == 1) state[j] = float4(((const device half4*)SIN)[off]);
      else state[j] = float4(((const device bfloat4*)SIN)[off]);
    }
  } else {
    for (int j = 0; j < RPS; j++) state[j] = float4(0.0f);
  }

  for (int r = 0; r < TOTAL; r++) {
    const float g = gates[r][0], beta = gates[r][1];
    const float4 kk = float4(ks[r][lane * 4], ks[r][lane * 4 + 1], ks[r][lane * 4 + 2], ks[r][lane * 4 + 3]);
    const float4 qq = float4(qs[r][lane * 4], qs[r][lane * 4 + 1], qs[r][lane * 4 + 2], qs[r][lane * 4 + 3]);
    const bool is_live = (r >= PR);
    const int lr = r - PR;
    for (int j = 0; j < RPS; j++) {
      const int dv = int(sg) * RPS + j;
      float4 st = state[j] * g;
      float kv = simd_sum(dot(st, kk));
      const float delta = (vs[r][dv] - kv) * beta;
      st = fma(kk, float4(delta), st);
      if (STATE_FMT == 1) st = float4(half4(st));
      else if (STATE_FMT == 2) st = float4(bfloat4(st));
      state[j] = st;
      if (is_live) {
        float out = simd_sum(dot(st, qq));
        if (lane == 0) ys[lr][dv] = float(bfloat(out));
      }
      if ((WRITE_MODE == 1 && r == TOTAL - 1) || (WRITE_MODE == 2 && r == PR - 1)) {
        const size_t off = sbase + size_t(j) * (DK / 4);
        if (STATE_FMT == 0) ((device float4*)SO)[off] = st;
        else if (STATE_FMT == 1) ((device half4*)SO)[off] = half4(st);
        else ((device bfloat4*)SO)[off] = bfloat4(st);
      }
    }
  }
  if (R > 0) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(sg) < R) {
      float ss = 0.0f;
      for (int i = 0; i < DV / 32; i++) { const float v = ys[sg][lane * (DV / 32) + i]; ss = fma(v, v, ss); }
      ss = simd_sum(ss);
      if (lane == 0) red[sg] = metal::rsqrt(ss / float(DV) + eps[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(t) < DV) {
      for (int lr = 0; lr < R; lr++) {
        const float y = float(bfloat(float(NW[t]) * float(bfloat(ys[lr][t] * red[lr]))));
        const float z = float(P[(PR + lr) * PW + C + hv * DV + int(t)]);
        OUT[lr * NV * DV + hv * DV + int(t)] = bfloat(y * fsig(z));
      }
    }
  }
"""

_GDN_PIPE_OPT_Q2 = r"""
  const uint t = thread_position_in_threadgroup.x;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const int hv = int(threadgroup_position_in_grid.x);
  const int hk = hv / (NV / NK);
  const int PR = dims[0];
  const int R = dims[1];
  const int TOTAL = PR + R;
  constexpr int C = 2 * NK * DK + NV * DV;
  constexpr int PW = C + NV * DV + 2 * NV;
  constexpr int RPS = DV / 32;
  threadgroup float qs[PIPE][DK], ks[PIPE][DK], vs[PIPE][DV];
  threadgroup float red[PIPE];
  threadgroup float gates[PIPE][2];

  int c = -1;
  if (int(t) < DK) c = hk * DK + int(t);
  else if (int(t) < 2 * DK) c = NK * DK + hk * DK + int(t) - DK;
  else if (int(t) < 2 * DK + DV) c = 2 * NK * DK + hv * DV + int(t) - 2 * DK;
  const bool writes_qk = (hv % (NV / NK)) == 0;

  for (int r = 0; r < TOTAL; r++) {
    if (c >= 0) {
      float conv = 0.0f;
      for (int tap = 0; tap < TAPS; tap++) {
        const int at = r + tap;
        const float xv = at < TAPS - 1 ? float(CS[at * C + c]) : float(P[(at - (TAPS - 1)) * PW + c]);
        conv = fma(float(CW[c * TAPS + tap]), xv, conv);
      }
      const float act = bsilu(conv);
      if (int(t) < DK) qs[r][t] = act;
      else if (int(t) < 2 * DK) ks[r][int(t) - DK] = act;
      else vs[r][int(t) - 2 * DK] = act;
      if (r >= PR && (c < 2 * NK * DK ? writes_qk : true)) {
        const int lr = r - PR;
        for (int j = 0; j < TAPS - 1; j++) {
          const int at = r + 1 + j;
          CSO[(lr * (TAPS - 1) + j) * C + c] = at < TAPS - 1 ? CS[at * C + c] : P[(at - (TAPS - 1)) * PW + c];
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int idx = int(sg); idx < 2 * TOTAL; idx += 32) {
    const int r = idx / 2;
    const bool isq = (idx % 2) == 0;
    threadgroup float* x = isq ? qs[r] : ks[r];
    float ss = 0.0f;
    for (int i = 0; i < DK / 32; i++) {
      const float v = x[lane * (DK / 32) + i];
      ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    const float inv = metal::rsqrt(ss + 1e-6f) * (isq ? metal::rsqrt(float(DK)) : 1.0f);
    for (int i = 0; i < DK / 32; i++) x[lane * (DK / 32) + i] *= inv;
  }
  if (int(sg) < TOTAL && lane == 0) {
    const int r = int(sg);
    const float b = float(P[r * PW + C + NV * DV + hv]);
    const float a = float(P[r * PW + C + NV * DV + NV + hv]);
    gates[r][0] = metal::exp(-metal::exp(float(ALOG[hv])) * fsoftplus(a + float(DT[hv])));
    gates[r][1] = bsig(b);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float4 state[RPS];
  const size_t sbase = (size_t(hv) * DV + sg * RPS) * (DK / 4) + lane;
  if (HAS_STATE) {
    for (int j = 0; j < RPS; j++) {
      const size_t off = sbase + size_t(j) * (DK / 4);
      if (STATE_FMT == 0) state[j] = ((const device float4*)SIN)[off];
      else if (STATE_FMT == 1) state[j] = float4(((const device half4*)SIN)[off]);
      else state[j] = float4(((const device bfloat4*)SIN)[off]);
    }
  } else {
    for (int j = 0; j < RPS; j++) state[j] = float4(0.0f);
  }

  for (int r = 0; r < TOTAL; r++) {
    const float g = gates[r][0], beta = gates[r][1];
    const float4 kk = float4(ks[r][lane * 4], ks[r][lane * 4 + 1], ks[r][lane * 4 + 2], ks[r][lane * 4 + 3]);
    const float4 qq = float4(qs[r][lane * 4], qs[r][lane * 4 + 1], qs[r][lane * 4 + 2], qs[r][lane * 4 + 3]);
    const bool is_live = (r >= PR);
    const int lr = r - PR;
    for (int j = 0; j < RPS; j++) {
      const int dv = int(sg) * RPS + j;
      float4 st = state[j] * g;
      float kv = simd_sum(dot(st, kk));
      const float delta = (vs[r][dv] - kv) * beta;
      st = fma(kk, float4(delta), st);
      if (STATE_FMT == 1) st = float4(half4(st));
      else if (STATE_FMT == 2) st = float4(bfloat4(st));
      state[j] = st;
      if (is_live) {
        float out = simd_sum(dot(st, qq));
        if (lane == 0) vs[lr][dv] = float(bfloat(out));
      }
      if ((WRITE_MODE == 1 && r == TOTAL - 1) || (WRITE_MODE == 2 && r == PR - 1)) {
        const size_t off = sbase + size_t(j) * (DK / 4);
        if (STATE_FMT == 0) ((device float4*)SO)[off] = st;
        else if (STATE_FMT == 1) ((device half4*)SO)[off] = half4(st);
        else ((device bfloat4*)SO)[off] = bfloat4(st);
      }
    }
  }
  if (R > 0) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(sg) < R) {
      float ss = 0.0f;
      for (int i = 0; i < DV / 32; i++) { const float v = vs[sg][lane * (DV / 32) + i]; ss = fma(v, v, ss); }
      ss = simd_sum(ss);
      if (lane == 0) red[sg] = metal::rsqrt(ss / float(DV) + eps[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(t) < DV) {
      for (int lr = 0; lr < R; lr++) {
        const float y = float(bfloat(float(NW[t]) * float(bfloat(vs[lr][t] * red[lr]))));
        const float z = float(P[(PR + lr) * PW + C + hv * DV + int(t)]);
        OUT[lr * NV * DV + hv * DV + int(t)] = bfloat(y * fsig(z));
      }
    }
  }
"""

_GDN_STEP_OPT = r"""
  const uint t = thread_position_in_threadgroup.x;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const int hv = int(threadgroup_position_in_grid.x);
  const int hk = hv / (NV / NK);
  const int PR = dims[0];
  const int R = dims[1];
  const int TOTAL = PR + R;
  constexpr int C = 2 * NK * DK + NV * DV;
  constexpr int PW = C + NV * DV + 2 * NV;
  constexpr int RPS = DV / 32;
  threadgroup float qs[DK], ks[DK], vs[DV], ys[DV];
  threadgroup float red_inv;
  threadgroup float gates[2];

  int c = -1;
  if (int(t) < DK) c = hk * DK + int(t);
  else if (int(t) < 2 * DK) c = NK * DK + hk * DK + int(t) - DK;
  else if (int(t) < 2 * DK + DV) c = 2 * NK * DK + hv * DV + int(t) - 2 * DK;
  const bool writes_qk = (hv % (NV / NK)) == 0;

  float4 state[RPS];
  const size_t sbase = (size_t(hv) * DV + sg * RPS) * (DK / 4) + lane;
  if (HAS_STATE) {
    for (int j = 0; j < RPS; j++) {
      const size_t off = sbase + size_t(j) * (DK / 4);
      if (STATE_FMT == 0) state[j] = ((const device float4*)SIN)[off];
      else if (STATE_FMT == 1) state[j] = float4(((const device half4*)SIN)[off]);
      else state[j] = float4(((const device bfloat4*)SIN)[off]);
    }
  } else {
    for (int j = 0; j < RPS; j++) state[j] = float4(0.0f);
  }

  for (int r = 0; r < TOTAL; r++) {
    const bool is_live = (r >= PR);
    const int lr = r - PR;
    if (c >= 0) {
      float conv = 0.0f;
      for (int tap = 0; tap < TAPS; tap++) {
        const int at = r + tap;
        const float xv = at < TAPS - 1 ? float(CS[at * C + c]) : float(P[(at - (TAPS - 1)) * PW + c]);
        conv = fma(float(CW[c * TAPS + tap]), xv, conv);
      }
      const float act = bsilu(conv);
      if (int(t) < DK) qs[t] = act;
      else if (int(t) < 2 * DK) ks[int(t) - DK] = act;
      else vs[int(t) - 2 * DK] = act;
      if (is_live && (c < 2 * NK * DK ? writes_qk : true)) {
        for (int j = 0; j < TAPS - 1; j++) {
          const int at = r + 1 + j;
          CSO[(lr * (TAPS - 1) + j) * C + c] = at < TAPS - 1 ? CS[at * C + c] : P[(at - (TAPS - 1)) * PW + c];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 2) {
      threadgroup float* x = sg == 0 ? qs : ks;
      float ss = 0.0f;
      for (int i = 0; i < DK / 32; i++) {
        const float v = x[lane * (DK / 32) + i];
        ss = fma(v, v, ss);
      }
      ss = simd_sum(ss);
      const float inv = metal::rsqrt(ss + 1e-6f) * (sg == 0 ? metal::rsqrt(float(DK)) : 1.0f);
      for (int i = 0; i < DK / 32; i++) x[lane * (DK / 32) + i] *= inv;
    } else if (sg == 2 && lane == 0) {
      const float b = float(P[r * PW + C + NV * DV + hv]);
      const float a = float(P[r * PW + C + NV * DV + NV + hv]);
      gates[0] = metal::exp(-metal::exp(float(ALOG[hv])) * fsoftplus(a + float(DT[hv])));
      gates[1] = bsig(b);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float g = gates[0], beta = gates[1];
    const float4 kk = float4(ks[lane * 4], ks[lane * 4 + 1], ks[lane * 4 + 2], ks[lane * 4 + 3]);
    const float4 qq = float4(qs[lane * 4], qs[lane * 4 + 1], qs[lane * 4 + 2], qs[lane * 4 + 3]);
    for (int j = 0; j < RPS; j++) {
      const int dv = int(sg) * RPS + j;
      float4 st = state[j] * g;
      float kv = simd_sum(dot(st, kk));
      const float delta = (vs[dv] - kv) * beta;
      st = fma(kk, float4(delta), st);
      if (STATE_FMT == 1) st = float4(half4(st));
      else if (STATE_FMT == 2) st = float4(bfloat4(st));
      state[j] = st;
      if (is_live) {
        float out = simd_sum(dot(st, qq));
        if (lane == 0) ys[dv] = float(bfloat(out));
      }
      if ((WRITE_MODE == 1 && r == TOTAL - 1) || (WRITE_MODE == 2 && r == PR - 1)) {
        const size_t off = sbase + size_t(j) * (DK / 4);
        if (STATE_FMT == 0) ((device float4*)SO)[off] = st;
        else if (STATE_FMT == 1) ((device half4*)SO)[off] = half4(st);
        else ((device bfloat4*)SO)[off] = bfloat4(st);
      }
    }
    if (is_live) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0) {
        float ss = 0.0f;
        for (int i = 0; i < DV / 32; i++) { const float v = ys[lane * (DV / 32) + i]; ss = fma(v, v, ss); }
        ss = simd_sum(ss);
        if (lane == 0) red_inv = metal::rsqrt(ss / float(DV) + eps[0]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (int(t) < DV) {
        const float y = float(bfloat(float(NW[t]) * float(bfloat(ys[t] * red_inv))));
        const float z = float(P[r * PW + C + hv * DV + int(t)]);
        OUT[lr * NV * DV + hv * DV + int(t)] = bfloat(y * fsig(z));
      }
    }
    if (r + 1 < TOTAL) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
"""

_GDN_SCAN_SPLIT = r"""
  const uint t = thread_position_in_threadgroup.x;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const int block_id = int(threadgroup_position_in_grid.x);
  const int hv = block_id / SPLIT;
  const int sub = block_id % SPLIT;
  const int hk = hv / (NV / NK);
  const int PR = dims[0];
  const int R = dims[1];
  const int TOTAL = PR + R;
  constexpr int C = 2 * NK * DK + NV * DV;
  constexpr int PW = C + NV * DV + 2 * NV;
  constexpr int DV_SUB = DV / SPLIT;
  constexpr int SG_PER_TG = DV_SUB / RPS;
  constexpr int TG_SIZE = SG_PER_TG * 32;
  const int dv0 = sub * DV_SUB;

  threadgroup float qs[DK], ks[DK], vs[DV_SUB];
  threadgroup float gates[2];
  const bool writes_qk = (sub == 0) && ((hv % (NV / NK)) == 0);

  float4 state[RPS];
  const size_t sbase = (size_t(hv) * DV + dv0 + sg * RPS) * (DK / 4) + lane;
  if (HAS_STATE) {
    for (int j = 0; j < RPS; j++) {
      const size_t off = sbase + size_t(j) * (DK / 4);
      if (STATE_FMT == 0) state[j] = ((const device float4*)SIN)[off];
      else if (STATE_FMT == 1) state[j] = float4(((const device half4*)SIN)[off]);
      else state[j] = float4(((const device bfloat4*)SIN)[off]);
    }
  } else {
    for (int j = 0; j < RPS; j++) state[j] = float4(0.0f);
  }

  for (int r = 0; r < TOTAL; r++) {
    const bool is_live = (r >= PR);
    const int lr = r - PR;
    for (int idx = int(t); idx < 2 * DK + DV_SUB; idx += TG_SIZE) {
      int c;
      if (idx < DK) c = hk * DK + idx;
      else if (idx < 2 * DK) c = NK * DK + hk * DK + (idx - DK);
      else c = 2 * NK * DK + hv * DV + dv0 + (idx - 2 * DK);
      float conv = 0.0f;
      for (int tap = 0; tap < TAPS; tap++) {
        const int at = r + tap;
        const float xv = at < TAPS - 1 ? float(CS[at * C + c]) : float(P[(at - (TAPS - 1)) * PW + c]);
        conv = fma(float(CW[c * TAPS + tap]), xv, conv);
      }
      const float act = bsilu(conv);
      if (idx < DK) qs[idx] = act;
      else if (idx < 2 * DK) ks[idx - DK] = act;
      else vs[idx - 2 * DK] = act;
      if (is_live && (idx < 2 * DK ? writes_qk : true)) {
        for (int j = 0; j < TAPS - 1; j++) {
          const int at = r + 1 + j;
          CSO[(lr * (TAPS - 1) + j) * C + c] = at < TAPS - 1 ? CS[at * C + c] : P[(at - (TAPS - 1)) * PW + c];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      float ss = 0.0f;
      for (int i = 0; i < DK / 32; i++) { const float v = qs[lane * (DK / 32) + i]; ss = fma(v, v, ss); }
      ss = simd_sum(ss);
      const float inv = metal::rsqrt(ss + 1e-6f) * metal::rsqrt(float(DK));
      for (int i = 0; i < DK / 32; i++) qs[lane * (DK / 32) + i] *= inv;
      if (lane == 0) {
        const float b = float(P[r * PW + C + NV * DV + hv]);
        const float a = float(P[r * PW + C + NV * DV + NV + hv]);
        gates[0] = metal::exp(-metal::exp(float(ALOG[hv])) * fsoftplus(a + float(DT[hv])));
        gates[1] = bsig(b);
      }
    } else if (sg == 1) {
      float ss = 0.0f;
      for (int i = 0; i < DK / 32; i++) { const float v = ks[lane * (DK / 32) + i]; ss = fma(v, v, ss); }
      ss = simd_sum(ss);
      const float inv = metal::rsqrt(ss + 1e-6f);
      for (int i = 0; i < DK / 32; i++) ks[lane * (DK / 32) + i] *= inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float g = gates[0], beta = gates[1];
    const float4 kk = float4(ks[lane * 4], ks[lane * 4 + 1], ks[lane * 4 + 2], ks[lane * 4 + 3]);
    const float4 qq = float4(qs[lane * 4], qs[lane * 4 + 1], qs[lane * 4 + 2], qs[lane * 4 + 3]);
    for (int j = 0; j < RPS; j++) {
      const int dv_local = int(sg) * RPS + j;
      float4 st = state[j] * g;
      float kv = simd_sum(dot(st, kk));
      const float delta = (vs[dv_local] - kv) * beta;
      st = fma(kk, float4(delta), st);
      if (STATE_FMT == 1) st = float4(half4(st));
      else if (STATE_FMT == 2) st = float4(bfloat4(st));
      state[j] = st;
      if (is_live) {
        float out = simd_sum(dot(st, qq));
        if (lane == 0) YRAW[(lr * NV + hv) * DV + dv0 + dv_local] = bfloat(out);
      }
      if ((WRITE_MODE == 1 && r == TOTAL - 1) || (WRITE_MODE == 2 && r == PR - 1)) {
        const size_t off = sbase + size_t(j) * (DK / 4);
        if (STATE_FMT == 0) ((device float4*)SO)[off] = st;
        else if (STATE_FMT == 1) ((device half4*)SO)[off] = half4(st);
        else ((device bfloat4*)SO)[off] = bfloat4(st);
      }
    }
    if (r + 1 < TOTAL) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
"""

_GDN_GATED_NORM = r"""
  const uint lane = thread_index_in_simdgroup;
  const int hv = int(threadgroup_position_in_grid.x);
  const int lr = int(threadgroup_position_in_grid.y);
  const int PR = dims[0];
  constexpr int C = 2 * NK * DK + NV * DV;
  constexpr int PW = C + NV * DV + 2 * NV;
  const size_t ybase = size_t(lr * NV + hv) * DV;
  const size_t zbase = size_t(PR + lr) * PW + C + size_t(hv) * DV;
  float yv[4];
  float ss = 0.0f;
  for (int i = 0; i < 4; i++) {
    yv[i] = float(YRAW[ybase + lane * 4 + i]);
    ss = fma(yv[i], yv[i], ss);
  }
  ss = simd_sum(ss);
  const float inv = metal::rsqrt(ss / float(DV) + eps[0]);
  for (int i = 0; i < 4; i++) {
    const int d = int(lane) * 4 + i;
    const float y = float(bfloat(float(NW[d]) * float(bfloat(yv[i] * inv))));
    const float z = float(P[zbase + d]);
    OUT[ybase + d] = bfloat(y * fsig(z));
  }
"""

PIPE_ROWS = 4
_FMT_MAP = {"fp32": (0, mx.float32), "fp16": (1, mx.float16), "bf16": (2, mx.bfloat16)}
_STATE_FORMAT = _FMT_MAP.get(os.environ.get("R07_GDN_STATE", "fp16").lower(), (1, mx.float16))
_OPT_ENABLED = os.environ.get("R07_GDN_OPT", "1") != "0"
_CKPT_INTERVAL = int(os.environ.get("R07_GDN_CKPT", "8"))
_SPLIT_FACTOR = int(os.environ.get("R07_GDN_SPLIT", "1"))
_Q2_GDN_OPT = os.environ.get("Q2_GDN_OPT", "1") != "0"


def state_format() -> tuple[int, mx.Dtype]:
    return _STATE_FORMAT


def opt_enabled() -> bool:
    return _OPT_ENABLED


def ckpt_interval() -> int:
    return _CKPT_INTERVAL


def split_factor() -> int:
    return _SPLIT_FACTOR


def held(rows: int) -> int:
    """Round state-buffer capacity to a multiple of eight for cache reuse, leaving rows past the requested count untouched."""

    return -(-rows // 8) * 8


def gdn_step(projected: mx.array, conv_state: mx.array, ssm_state: mx.array | None, conv_weight: mx.array,
             a_log: mx.array, dt_bias: mx.array, norm_weight: mx.array, eps: mx.array, *, nk: int, nv: int,
             dk: int, dv: int) -> tuple[mx.array, mx.array, mx.array]:
    """Original stock gdn_step (kept for R07_GDN_OPT=0 fallback and direct tests)."""

    rows = int(projected.shape[0])
    channels = 2 * nk * dk + nv * dv
    taps = int(conv_weight.shape[-1])
    if dk != 128 or dv != 128:
        raise ValueError("gdn_step: written for 128-dim heads")
    has_state = ssm_state is not None
    state = ssm_state if has_state else consts.get(("no state", nv, dv, dk))
    if state is None:
        state = consts[("no state", nv, dv, dk)] = mx.zeros((nv, dv, dk), dtype=mx.float32)
    pipe = rows <= PIPE_ROWS
    run = kernel("q4_gdn_pipe" if pipe else "q4_gdn_step", _GDN_PIPE if pipe else _GDN_STEP,
                 ["P", "CS", "SIN", "CW", "ALOG", "DT", "NW", "eps", "rows"], ["OUT", "CSO", "SO"])
    out, conv_rows, ssm_rows = run(
        inputs=[projected, conv_state, state, conv_weight, a_log, dt_bias, norm_weight, eps, count(rows)],
        template=[("NK", nk), ("NV", nv), ("DK", dk), ("DV", dv), ("TAPS", taps), ("HAS_STATE", int(has_state))]
        + ([("PIPE", PIPE_ROWS)] if pipe else []),
        grid=(nv * 1024, 1, 1), threadgroup=(1024, 1, 1),
        output_shapes=[(rows, nv * dv), (held(rows), taps - 1, channels), (held(rows), nv, dv, dk)],
        output_dtypes=[mx.bfloat16, conv_state.dtype, mx.float32])
    return out, conv_rows, ssm_rows


def gdn_step_opt(projected: mx.array, conv_state: mx.array, ssm_state: mx.array | None, conv_weight: mx.array,
                 a_log: mx.array, dt_bias: mx.array, norm_weight: mx.array, eps: mx.array, *, nk: int, nv: int,
                 dk: int, dv: int, replay_rows: int = 0, write_mode: int = 1
                 ) -> tuple[mx.array, mx.array, mx.array]:
    """Optimized GDN step: single-row/deferred state write, fused replay rows, float4/half4/bfloat4 state."""

    total = int(projected.shape[0])
    live = total - int(replay_rows)
    channels = 2 * nk * dk + nv * dv
    taps = int(conv_weight.shape[-1])
    if dk != 128 or dv != 128:
        raise ValueError("gdn_step_opt: written for 128-dim heads")
    fmt_id, fmt_dtype = state_format()
    has_state = ssm_state is not None
    if has_state:
        state = ssm_state if ssm_state.dtype == fmt_dtype else ssm_state.astype(fmt_dtype)
    else:
        state = consts.get(("no state", nv, dv, dk, fmt_id))
        if state is None:
            state = consts[("no state", nv, dv, dk, fmt_id)] = mx.zeros((nv, dv, dk), dtype=fmt_dtype)
    so_shape = (1, nv, dv, dk) if write_mode > 0 else (1,)
    cso_shape = (max(live, 1), taps - 1, channels)
    out_shape = (max(live, 1), nv * dv)
    dims_arr = ints((int(replay_rows), live))
    sp = split_factor()

    if sp > 1 and live > 0:
        tg_th = (dv // sp // 4) * 32
        run_s = kernel("r07_gdn_scan_split", _GDN_SCAN_SPLIT,
                       ["P", "CS", "SIN", "CW", "ALOG", "DT", "dims"], ["YRAW", "CSO", "SO"])
        yraw, conv_rows, ssm_out = run_s(
            inputs=[projected, conv_state, state, conv_weight, a_log, dt_bias, dims_arr],
            template=[("NK", nk), ("NV", nv), ("DK", dk), ("DV", dv), ("TAPS", taps),
                      ("HAS_STATE", int(has_state)), ("SPLIT", sp), ("RPS", 4),
                      ("WRITE_MODE", write_mode), ("STATE_FMT", fmt_id)],
            grid=(nv * sp * tg_th, 1, 1), threadgroup=(tg_th, 1, 1),
            output_shapes=[(live, nv, dv), cso_shape, so_shape],
            output_dtypes=[mx.bfloat16, conv_state.dtype, fmt_dtype])
        run_n = kernel("r07_gdn_gated_norm", _GDN_GATED_NORM, ["YRAW", "P", "NW", "eps", "dims"], ["OUT"])
        out = run_n(
            inputs=[yraw, projected, norm_weight, eps, dims_arr],
            template=[("NK", nk), ("NV", nv), ("DK", dk), ("DV", dv)],
            grid=(nv * 32, live, 1), threadgroup=(32, 1, 1),
            output_shapes=[out_shape], output_dtypes=[mx.bfloat16])[0]
        return out, conv_rows, ssm_out

    if _Q2_GDN_OPT and total <= 20:
        pipe_cap = 4 if total <= 4 else (8 if total <= 8 else (16 if total <= 16 else 20))
        run = kernel("q2_gdn_pipe_opt", _GDN_PIPE_OPT_Q2,
                     ["P", "CS", "SIN", "CW", "ALOG", "DT", "NW", "eps", "dims"], ["OUT", "CSO", "SO"])
        out, conv_rows, ssm_out = run(
            inputs=[projected, conv_state, state, conv_weight, a_log, dt_bias, norm_weight, eps, dims_arr],
            template=[("NK", nk), ("NV", nv), ("DK", dk), ("DV", dv), ("TAPS", taps),
                      ("HAS_STATE", int(has_state)), ("PIPE", pipe_cap),
                      ("WRITE_MODE", write_mode), ("STATE_FMT", fmt_id)],
            grid=(nv * 1024, 1, 1), threadgroup=(1024, 1, 1),
            output_shapes=[out_shape, cso_shape, so_shape],
            output_dtypes=[mx.bfloat16, conv_state.dtype, fmt_dtype])
        return out, conv_rows, ssm_out

    if total <= 8:
        pipe_cap = 4 if total <= 4 else 8
        run = kernel("r07_gdn_pipe_opt", _GDN_PIPE_OPT,
                     ["P", "CS", "SIN", "CW", "ALOG", "DT", "NW", "eps", "dims"], ["OUT", "CSO", "SO"])
        out, conv_rows, ssm_out = run(
            inputs=[projected, conv_state, state, conv_weight, a_log, dt_bias, norm_weight, eps, dims_arr],
            template=[("NK", nk), ("NV", nv), ("DK", dk), ("DV", dv), ("TAPS", taps),
                      ("HAS_STATE", int(has_state)), ("PIPE", pipe_cap),
                      ("WRITE_MODE", write_mode), ("STATE_FMT", fmt_id)],
            grid=(nv * 1024, 1, 1), threadgroup=(1024, 1, 1),
            output_shapes=[out_shape, cso_shape, so_shape],
            output_dtypes=[mx.bfloat16, conv_state.dtype, fmt_dtype])
        return out, conv_rows, ssm_out

    run = kernel("r07_gdn_step_opt", _GDN_STEP_OPT,
                 ["P", "CS", "SIN", "CW", "ALOG", "DT", "NW", "eps", "dims"], ["OUT", "CSO", "SO"])
    out, conv_rows, ssm_out = run(
        inputs=[projected, conv_state, state, conv_weight, a_log, dt_bias, norm_weight, eps, dims_arr],
        template=[("NK", nk), ("NV", nv), ("DK", dk), ("DV", dv), ("TAPS", taps),
                  ("HAS_STATE", int(has_state)), ("WRITE_MODE", write_mode), ("STATE_FMT", fmt_id)],
        grid=(nv * 1024, 1, 1), threadgroup=(1024, 1, 1),
        output_shapes=[out_shape, cso_shape, so_shape],
        output_dtypes=[mx.bfloat16, conv_state.dtype, fmt_dtype])
    return out, conv_rows, ssm_out


def _gdn_source(streams: int) -> str:
    src = _GDN_STEP
    swaps = [
        ("  const int R = rows[0];\n",
         "  const int sb = int(threadgroup_position_in_grid.y);\n"
         "  const int row0 = STARTS[sb];\n"
         "  const int R = STARTS[sb + 1] - row0;\n"
         f"  const device bfloat* CSb = {pick('CS', streams, 'sb')};\n"
         f"  const device STATE_T* SINb = {pick('SIN', streams, 'sb')};\n"),
        ("state[j][i] = HAS_STATE ? SIN[(size_t(hv) * DV + sg * RPS + j) * DK + lane * 4 + i] : 0.0f;",
         "state[j][i] = HAS_STATE ? float(SINb[(size_t(hv) * DV + sg * RPS + j) * DK + lane * 4 + i]) : 0.0f;"),
        ("const float xv = at < TAPS - 1 ? float(CS[at * C + c]) : float(P[(at - (TAPS - 1)) * PW + c]);",
         "const float xv = at < TAPS - 1 ? float(CSb[at * C + c]) : float(P[(row0 + at - (TAPS - 1)) * PW + c]);"),
        ("CSO[(r * (TAPS - 1) + j) * C + c] = at < TAPS - 1 ? CS[at * C + c] : P[(at - (TAPS - 1)) * PW + c];",
         "CSO[((row0 + r) * (TAPS - 1) + j) * C + c] = at < TAPS - 1 ? CSb[at * C + c] : "
         "P[(row0 + at - (TAPS - 1)) * PW + c];"),
        ("const float b = float(P[r * PW + C + NV * DV + hv]);",
         "const float b = float(P[(row0 + r) * PW + C + NV * DV + hv]);"),
        ("const float a = float(P[r * PW + C + NV * DV + NV + hv]);",
         "const float a = float(P[(row0 + r) * PW + C + NV * DV + NV + hv]);"),
        ("        state[j][i] = state[j][i] + kk[i] * delta;\n",
         "        state[j][i] = float(STATE_T(state[j][i] + kk[i] * delta));\n"),
        ("SO[((size_t(r) * NV + hv) * DV + dv) * DK + lane * 4 + i] = state[j][i];",
         "SO[((size_t(row0 + r) * NV + hv) * DV + dv) * DK + lane * 4 + i] = STATE_T(state[j][i]);"),
        ("const float z = float(P[r * PW + C + hv * DV + int(t)]);",
         "const float z = float(P[(row0 + r) * PW + C + hv * DV + int(t)]);"),
        ("OUT[r * NV * DV + hv * DV + int(t)] = bfloat(y * fsig(z));",
         "OUT[(row0 + r) * NV * DV + hv * DV + int(t)] = bfloat(y * fsig(z));"),
    ]
    for old, new in swaps:
        if src.count(old) != 1:
            raise RuntimeError(f"gdn_step source changed; cannot derive the multi-stream variant at: {old!r}")
        src = src.replace(old, new)
    return src


def gdn_step_multi(projected: mx.array, conv_states: Sequence[mx.array], ssm_states: Sequence[mx.array],
                   rows: Sequence[int], conv_weight: mx.array, a_log: mx.array, dt_bias: mx.array,
                   norm_weight: mx.array, eps: mx.array, *, nk: int, nv: int, dk: int, dv: int
                   ) -> tuple[mx.array, mx.array, mx.array]:
    """Scan each stream's rows in order from its own conv and recurrent state."""

    streams = len(rows)
    if not 1 <= streams <= MAX_STREAMS or len(conv_states) != streams or len(ssm_states) != streams:
        raise ValueError(f"gdn_step_multi: 1-{MAX_STREAMS} streams, a conv and a recurrent state each")
    if dk != 128 or dv != 128:
        raise ValueError("gdn_step_multi: written for 128-dim heads")
    total = int(projected.shape[0])
    if sum(int(n) for n in rows) != total or min(int(n) for n in rows) < 1:
        raise ValueError("gdn_step_multi: rows must cover the projected rows, one or more a stream")
    channels = 2 * nk * dk + nv * dv
    taps = int(conv_weight.shape[-1])
    starts = [0]
    for n in rows:
        starts.append(starts[-1] + int(n))
    fmt_id, fmt_dtype = state_format() if opt_enabled() else (0, mx.float32)
    type_name = ("float", "half", "bfloat")[fmt_id]
    ssms = [s if s.dtype == fmt_dtype else s.astype(fmt_dtype) for s in ssm_states]
    names = (["P"] + [f"CS{b}" for b in range(streams)] + [f"SIN{b}" for b in range(streams)]
             + ["CW", "ALOG", "DT", "NW", "eps", "STARTS"])
    run = kernel(f"q4_gdn_step_multi{streams}_{type_name}",
                 lambda: _gdn_source(streams).replace("STATE_T", type_name), names, ["OUT", "CSO", "SO"])
    out, conv_rows, ssm_rows = run(
        inputs=[projected, *conv_states, *ssms, conv_weight, a_log, dt_bias, norm_weight, eps, ints(starts)],
        template=[("NK", nk), ("NV", nv), ("DK", dk), ("DV", dv), ("TAPS", taps), ("HAS_STATE", 1)],
        grid=(nv * 1024, streams, 1), threadgroup=(1024, 1, 1),
        output_shapes=[(total, nv * dv), (held(total), taps - 1, channels), (held(total), nv, dv, dk)],
        output_dtypes=[mx.bfloat16, conv_states[0].dtype, fmt_dtype])
    return out, conv_rows, ssm_rows
