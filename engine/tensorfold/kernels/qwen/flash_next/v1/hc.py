"""Hyper-connections: write a block back into the residual streams, then mix them into the next block's input."""

from __future__ import annotations

import os
import mlx.core as mx

from tensorfold.kernels.qwen.flash_next.v1.base import (AFFINE_HEADER, AFFINE_MMA_HEADER, MMA_HEADER,
                                                        QDOT_HEADER, QWeights, count, edited, kernel)

_WRITEBACK = "hv = float(bfloat(hv + float(bfloat(branch * float(INJ[r * S + s])))));"

_BRANCH_PLAIN = "const float branch = float(BR[r * D + d]);"

_BRANCH_GROUPED = r"""float routed = 0.0f;
      for (int k = 0; k < TOPK; k++) routed = fma(float(Y[(r * (TOPK + 1) + k) * D + d]), WTS[r * TOPK + k], routed);
      const float shared = float(bfloat(float(Y[(r * (TOPK + 1) + TOPK) * D + d]) * bsig(float(bfloat(LG[r * NL + NL - 1])))));
      const float branch = float(bfloat(float(bfloat(routed)) + shared));"""

_HC_NORM = r"""
  // Threadgroup (j, r): dims 256 j .. 256 j + 255 of row r in every stream: write the block's branch back into the
  // S streams (bf16 ops) and each stream's partial sum of squares over these dims (fp32, simdgroups in order).
  // Consumers take a stream's inverse RMS from its NT partials, added in j order.
  const uint t = thread_position_in_threadgroup.x;
  const uint lane = thread_index_in_simdgroup;
  const uint g = simdgroup_index_in_threadgroup;
  const int j = int(threadgroup_position_in_grid.x);
  const int r = int(threadgroup_position_in_grid.y);
  constexpr int W = S * D;
  constexpr int NT = D / 256;
  threadgroup float part[8][S];
  const int d = j * 256 + int(t);
  float ss[S];
  BRANCH
  for (int s = 0; s < S; s++) {
    const int e = s * D + d;
    float hv = float(H[r * W + e]);
    WRITEBACK
    HN[r * W + e] = bfloat(hv);
    ss[s] = simd_sum(hv * hv);
  }
  if (lane == 0) for (int s = 0; s < S; s++) part[g][s] = ss[s];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < S) {
    float total = 0.0f;
    for (int k = 0; k < 8; k++) total += part[k][t];
    SSP[(r * NT + j) * S + t] = total;
  }
"""

RINV = r"""
inline float stream_rinv(const device float* ssp, int r, int s, int nt, int streams, int dims, float eps) {
  float total = 0.0f;
  for (int j = 0; j < nt; j++) total += ssp[(r * nt + j) * streams + s];
  return metal::rsqrt(total / float(dims) + eps);
}
"""

def hc_norm(h: mx.array, *, streams: int, write_back: str = "none", branch: tuple[mx.array, ...] = (),
            inject: mx.array | None = None) -> tuple[mx.array, mx.array]:
    """Write the previous block into residual streams and return h_new with fp32 partial sums of squares for hc_project."""

    rows, wide = h.shape
    dims = wide // streams
    if dims % 256:
        raise ValueError("hc_norm: D must be a multiple of 256")
    names, inputs = ["H"], [h]
    if write_back == "none":
        make = lambda: _HC_NORM.replace("BRANCH", "").replace("WRITEBACK", "")          # noqa: E731
    elif write_back == "plain":
        if inject is None:
            raise ValueError("hc_norm: write-back needs the previous inject gates")
        make = lambda: _HC_NORM.replace("WRITEBACK", _WRITEBACK).replace("BRANCH", _BRANCH_PLAIN)  # noqa: E731
        names += ["INJ", "BR"]
        inputs += [inject, branch[0]]
    elif write_back == "grouped":
        if inject is None:
            raise ValueError("hc_norm: write-back needs the previous inject gates")
        y, weights, logits = branch
        make = lambda: _HC_NORM.replace("WRITEBACK", _WRITEBACK).replace("BRANCH", _BRANCH_GROUPED)  # noqa: E731
        names += ["INJ", "Y", "WTS", "LG"]
        inputs += [inject, y, weights, logits]
        extra = [("TOPK", int(weights.shape[-1])), ("NL", int(logits.shape[-1]))]
    else:
        raise ValueError(f"hc_norm: unknown write-back {write_back!r}")
    run = kernel(f"q4_hc_norm_{write_back}", make, names, ["HN", "SSP"])
    template = [("S", streams), ("D", dims)] + (extra if write_back == "grouped" else [])
    return tuple(run(inputs=inputs, template=template, grid=(dims, rows, 1),
                        threadgroup=(256, 1, 1), output_shapes=[(rows, wide), (rows, dims // 256, streams)],
                        output_dtypes=[mx.bfloat16, mx.float32]))

_DOWN_MMA = r"""
  // Split-K down projection of the normed streams on the matrix units, every row reading the weights once:
  // threadgroup (i, k, t) takes outputs 8 i .. 8 i + 7 over input groups 32 k .. 32 k + 31 for rows 8 t .. 8 t + 7
  // (rows past R read row R - 1, dropped); simdgroup c of 8 takes 4 of the groups, and the 8 add in order into
  // PART[k][r][o], which the up projection sums in k order.
  const uint lane = thread_index_in_simdgroup;
  const int c = int(simdgroup_index_in_threadgroup);
  const uint t = thread_position_in_threadgroup.x;
  const int qid = int(lane) / 4;
  const int fm = (qid & 4) + ((int(lane) / 2) % 4);
  const int fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
  const int R = rows[0];
  constexpr int W = S * D, G = W / 32;
  const int nb = int(threadgroup_position_in_grid.x) * 8;
  const int k = int(threadgroup_position_in_grid.y);
  const int rb = int(threadgroup_position_in_grid.z) * 8;
  threadgroup float rinv[8 * S];
  threadgroup float red[8][64];
  if (t < 8 * S) rinv[t] = stream_rinv(SSP, min(rb + int(t) / S, R - 1), int(t) % S, D / 256, S, D, eps[0]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int o = min(nb + fm, ND - 1);
  const int ra = min(rb + fn, R - 1), rc = min(rb + fn + 1, R - 1);
  const device uint* wq = QW + size_t(o) * (W / 8) + fn / 2;
  float acc0 = 0.0f, acc1 = 0.0f;
  for (int j = 0; j < 4; j++) {
    const int g = 32 * k + 4 * c + j;
    const int e0 = 32 * g + 8 * (fm / 2);            // the lane's 8 inputs (one stream: D % 8 == 0)
    const float ia = rinv[(ra - rb) * S + e0 / D], ic = rinv[(rc - rb) * S + e0 / D];
    const uint4 ha = ((const device uint4*)HN)[(size_t(ra) * W + e0) / 8];
    const uint4 hc = ((const device uint4*)HN)[(size_t(rc) * W + e0) / 8];
    float xa[8], xc[8];
    for (int i = 0; i < 8; i++) {
      const float w = NW[e0 + i];
      xa[i] = float(bfloat((bfv(ha, i) * ia) * w));
      xc[i] = float(bfloat((bfv(hc, i) * ic) * w));
    }
    mma_group(wq[4 * g], xa, xc, fm, float(QS[size_t(o) * G + g]), float(QB[size_t(o) * G + g]), acc0, acc1);
  }
  red[c][2 * lane] = acc0;
  red[c][2 * lane + 1] = acc1;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < 64) {
    float v = 0.0f;
    for (int cc = 0; cc < 8; cc++) v += red[cc][t];
    const int l = int(t) / 2, lq = l / 4;
    const int out = nb + (lq & 4) + ((l / 2) % 4), row = rb + (lq & 2) * 2 + (l % 2) * 2 + int(t) % 2;
    if (out < ND && row < R) PART[(size_t(k) * R + row) * ND + out] = v;
  }
"""

_UP_MMA = r"""
  // The up projection for dims d0 .. d0 + DT - 1 of every stream x 8 rows, every row reading the weights once.
  // Prologue: the down projection's outputs from the split-K partials (summed in chunk order) -> bf16 -> / S ->
  // bf16 -> SiLU (bf16) for the rows here; threadgroup 0 of a row tile also writes their inject gates 2 sigmoid.
  // Simdgroup s takes up rows s D + d0 .. (DT / 8 tiles of 8); then sigmoid of each (bf16) times the normed stream
  // (bf16), summed over the streams in order, / S, into MIXED.
  const uint lane = thread_index_in_simdgroup;
  const int s = int(simdgroup_index_in_threadgroup);
  const uint t = thread_position_in_threadgroup.x;
  const int qid = int(lane) / 4;
  const int fm = (qid & 4) + ((int(lane) / 2) % 4);
  const int fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
  const int R = rows[0];
  constexpr int W = S * D, GL = LOW / 32, TT = DT / 8;
  const int d0 = int(threadgroup_position_in_grid.x) * DT;
  const int rb = int(threadgroup_position_in_grid.y) * 8;
  const int nr = min(8, R - rb);                       // rows of this tile
  threadgroup float rinv[8 * S];
  threadgroup float act[8][LOW];
  threadgroup float prod[S][DT][8];
  if (t < 8 * S) rinv[t] = stream_rinv(SSP, min(rb + int(t) / S, R - 1), int(t) % S, D / 256, S, D, eps[0]);
  for (int i = int(t); i < nr * ND; i += 32 * S) {
    const int r = i / ND, cc = i % ND;
    float v = 0.0f;
    for (int k = 0; k < KS; k++) v += PART[(size_t(k) * R + rb + r) * ND + cc];
    const float v4 = float(bfloat(float(bfloat(v)) / float(S)));
    if (cc < LOW) act[r][cc] = bsilu(v4);
    else if (threadgroup_position_in_grid.x == 0) INJOUT[(rb + r) * S + (cc - LOW)] = bfloat(2.0f * bsig(v4));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int ra = min(fn, nr - 1), rc = min(fn + 1, nr - 1);
  for (int tt = 0; tt < TT; tt++) {
    const int o = s * D + d0 + 8 * tt + fm;
    const device uint* wq = QW + size_t(o) * (LOW / 8) + fn / 2;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int g = 0; g < GL; g++) {
      const int e0 = 32 * g + 8 * (fm / 2);
      float xa[8], xc[8];
      for (int i = 0; i < 8; i++) { xa[i] = act[ra][e0 + i]; xc[i] = act[rc][e0 + i]; }
      mma_group(wq[4 * g], xa, xc, fm, float(QS[size_t(o) * GL + g]), float(QB[size_t(o) * GL + g]), acc0, acc1);
    }
    for (int e = 0; e < 2; e++) {
      const int row = rb + min(fn + e, nr - 1);
      const float normed = float(bfloat((float(HN[size_t(row) * W + o]) * rinv[(row - rb) * S + s]) * NW[o]));
      prod[s][8 * tt + fm][fn + e] = float(bfloat(bsig(float(bfloat(e ? acc1 : acc0))) * normed));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = int(t); i < DT * 8; i += 32 * S) {
    const int d = i / 8, r = i % 8;
    float total = 0.0f;
    for (int k = 0; k < S; k++) total += prod[k][d][r];
    if (r < nr) MIXED[size_t(rb + r) * D + d0 + d] = bfloat(total / float(S));
  }
"""


_SCALAR_HEADER = r"""
// one group's product sum on the MMA path, scalar and in its order: steps st 0..3, each an fp32 FMA chain over
// k 0..7 (input 8 (k / 2) + 2 st + k % 2, nibble left in place, input scaled by 2^-4e)
inline float scalar_group(const device uint* w, const threadgroup float* x) {
  const uint4 q = *((const device uint4*)w);
  float p = 0.0f;
  for (int st = 0; st < 4; st++) {
    for (int k = 0; k < 8; k++) {
      const int e = 2 * st + k % 2;
      p = fma(float(q[k / 2] & (0xFu << (4 * e))), x[8 * (k / 2) + e] * pre4(e), p);
    }
  }
  return p;
}
// a group's input sum as the MMA path's group_sums takes it: each run of 8 left to right, then pairs of runs
inline float scalar_sum(const threadgroup float* x) {
  float s[4];
  for (int m = 0; m < 4; m++) {
    s[m] = x[8 * m];
    for (int i = 1; i < 8; i++) s[m] += x[8 * m + i];
  }
  return (s[0] + s[1]) + (s[2] + s[3]);
}
"""

_DOWN_ROW = r"""
  // The down projection of one row, bit for bit the MMA path's: threadgroup (i, k, r) takes outputs 32 i ..
  // 32 i + 31 over input groups 32 k .. 32 k + 31 of row r. Thread (g, o) takes one group's product sum; then,
  // as the MMA path, 8 chains of 4 groups each (scale and bias folded in order) add in order into PART[k][r][o].
  const uint t = thread_position_in_threadgroup.x;
  const int R = rows[0];
  constexpr int W = S * D, G = W / 32;
  const int ob = int(threadgroup_position_in_grid.x) * 32;
  const int k = int(threadgroup_position_in_grid.y);
  const int r = int(threadgroup_position_in_grid.z);
  threadgroup float xs[1024];
  threadgroup float vs[32];
  threadgroup float ps[32][32];
  threadgroup float red[8][32];
  {
    const int e = 1024 * k + int(t);
    const float ri = stream_rinv(SSP, r, e / D, D / 256, S, D, eps[0]);
    xs[t] = float(bfloat((float(HN[size_t(r) * W + e]) * ri) * NW[e]));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < 32) vs[t] = scalar_sum(xs + 32 * t);
  const int gl = int(t) / 32, ol = int(t) % 32;
  const int o = min(ob + ol, ND - 1);
  ps[gl][ol] = scalar_group(QW + size_t(o) * (W / 8) + 4 * (32 * k + gl), xs + 32 * gl);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < 256) {
    const int c = int(t) / 32;
    float acc = 0.0f;
    for (int j = 0; j < 4; j++) {
      const int g = 32 * k + 4 * c + j;
      acc = fma(float(QB[size_t(o) * G + g]), vs[4 * c + j],
                fma(float(QS[size_t(o) * G + g]), ps[4 * c + j][ol], acc));
    }
    red[c][ol] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < 32 && ob + ol < ND) {
    float v = 0.0f;
    for (int c = 0; c < 8; c++) v += red[c][ol];
    PART[(size_t(k) * R + r) * ND + ob + ol] = v;
  }
"""

_UP_ROW = r"""
  // The up projection of one row, bit for bit the MMA path's: threadgroup (i, r) takes dims 8 i .. 8 i + 7 of the
  // S streams. The prologue is the MMA path's; thread (g, s, d) takes one group's product sum, then each output's
  // chain over the groups in order, the sigmoid times the normed stream, summed over the streams in order.
  const uint t = thread_position_in_threadgroup.x;
  const int R = rows[0];
  constexpr int W = S * D, GL = LOW / 32, NO = 8 * S;
  const int d0 = int(threadgroup_position_in_grid.x) * 8;
  const int r = int(threadgroup_position_in_grid.z);
  threadgroup float act[LOW];
  threadgroup float vs[GL];
  threadgroup float ps[GL][NO];
  threadgroup float prod[S][8];
  for (int cc = int(t); cc < ND; cc += GL * NO) {
    float v = 0.0f;
    for (int k = 0; k < KS; k++) v += PART[(size_t(k) * R + r) * ND + cc];
    const float v4 = float(bfloat(float(bfloat(v)) / float(S)));
    if (cc < LOW) act[cc] = bsilu(v4);
    else if (threadgroup_position_in_grid.x == 0) INJOUT[r * S + (cc - LOW)] = bfloat(2.0f * bsig(v4));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (int(t) < GL) vs[t] = scalar_sum(act + 32 * t);
  const int g = int(t) / NO, n = int(t) % NO;
  const int s = n / 8, o = s * D + d0 + n % 8;
  ps[g][n] = scalar_group(QW + size_t(o) * (LOW / 8) + 4 * g, act + 32 * g);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (int(t) < NO) {
    float acc = 0.0f;
    for (int gg = 0; gg < GL; gg++)
      acc = fma(float(QB[size_t(o) * GL + gg]), vs[gg], fma(float(QS[size_t(o) * GL + gg]), ps[gg][n], acc));
    const float normed = float(bfloat((float(HN[size_t(r) * W + o]) * stream_rinv(SSP, r, s, D / 256, S, D, eps[0]))
                                      * NW[o]));
    prod[s][n % 8] = float(bfloat(bsig(float(bfloat(acc))) * normed));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (int(t) < 8) {
    float total = 0.0f;
    for (int k = 0; k < S; k++) total += prod[k][t];
    MIXED[size_t(r) * D + d0 + int(t)] = bfloat(total / float(S));
  }
"""

_W_DOWN = ("constexpr int W = S * D, G = W / 32;", "constexpr int W = S * D, G = W / GS;")
_DOWN_MMA_Q = edited(_DOWN_MMA, [_W_DOWN, (
    "const device uint* wq = QW + size_t(o) * (W / 8) + fn / 2;",
    "const device uint* wq = QW + size_t(o) * (W * BITS / 32);"), (
    "mma_group(wq[4 * g], xa, xc, fm, float(QS[size_t(o) * G + g]), float(QB[size_t(o) * G + g]), acc0, acc1);",
    "mma_chunk<BITS>(wq + g * BITS, xa, xc, fm, fn, float(QS[size_t(o) * G + g * 32 / GS]),\n"
    "                    float(QB[size_t(o) * G + g * 32 / GS]), acc0, acc1);")])
_UP_MMA_Q = edited(_UP_MMA, [(
    "const device uint* wq = QW + size_t(o) * (LOW / 8) + fn / 2;",
    "const device uint* wq = QW + size_t(o) * (LOW * BITS / 32);"), (
    "mma_group(wq[4 * g], xa, xc, fm, float(QS[size_t(o) * GL + g]), float(QB[size_t(o) * GL + g]), acc0, acc1);",
    "mma_chunk<BITS>(wq + g * BITS, xa, xc, fm, fn, float(QS[size_t(o) * (LOW / GS) + g * 32 / GS]),\n"
    "                      float(QB[size_t(o) * (LOW / GS) + g * 32 / GS]), acc0, acc1);")])
_DOWN_ROW_Q = edited(_DOWN_ROW, [_W_DOWN, (
    "ps[gl][ol] = scalar_group(QW + size_t(o) * (W / 8) + 4 * (32 * k + gl), xs + 32 * gl);",
    "ps[gl][ol] = scalar_chunk<BITS>(QW + size_t(o) * (W * BITS / 32) + (32 * k + gl) * BITS, xs + 32 * gl);"), (
    "acc = fma(float(QB[size_t(o) * G + g]), vs[4 * c + j],\n                fma(float(QS[size_t(o) * G + g]),",
    "acc = fma(float(QB[size_t(o) * G + g * 32 / GS]), vs[4 * c + j],\n"
    "                fma(float(QS[size_t(o) * G + g * 32 / GS]),")])
_UP_ROW_Q = edited(_UP_ROW, [(
    "ps[g][n] = scalar_group(QW + size_t(o) * (LOW / 8) + 4 * g, act + 32 * g);",
    "ps[g][n] = scalar_chunk<BITS>(QW + size_t(o) * (LOW * BITS / 32) + g * BITS, act + 32 * g);"), (
    "acc = fma(float(QB[size_t(o) * GL + gg]), vs[gg], fma(float(QS[size_t(o) * GL + gg]), ps[gg][n], acc));",
    "acc = fma(float(QB[size_t(o) * (LOW / GS) + gg * 32 / GS]), vs[gg],\n"
    "                fma(float(QS[size_t(o) * (LOW / GS) + gg * 32 / GS]), ps[gg][n], acc));")])
_AFFINE_HEADERS = QDOT_HEADER + RINV + MMA_HEADER + AFFINE_HEADER + AFFINE_MMA_HEADER


def _names(down: QWeights, up: QWeights, base: str) -> tuple[tuple, tuple, str, str]:
    """(down template, up template, down kernel name, up kernel name): the original kernels for 4-bit group 32."""

    if down.q4 and up.q4:
        return (), (), f"q4_hc_down_{base}", f"q4_hc_up_{base}"
    return ((("BITS", down.bits), ("GS", down.group)), (("BITS", up.bits), ("GS", up.group)),
            f"qa_hc_down_{base}", f"qa_hc_up_{base}")


def hc_project(h_new: mx.array, ssp: mx.array, down: QWeights, up: QWeights, norm_scale: mx.array, *,
               eps: mx.array, streams: int, low: int, dims_a_group: int = 0) -> tuple[mx.array, mx.array]:
    """Return mixed rows and inject gates with padding unset; dims_a_group changes performance without changing results."""

    rows, wide = h_new.shape
    dims = wide // streams
    groups = wide // 32
    splits = groups // 32
    dt = dims_a_group or (8 if rows <= 4 else (16 if rows <= 16 else 32))
    if groups % 32 or low % 32 or dims % dt or dt % 8:
        raise ValueError("hc_project: S * D a multiple of 1024, LOW of 32, D of the dims a threadgroup")
    nd = down.rows
    if rows <= SCALAR_ROWS:
        return _project_rows(h_new, ssp, down, up, norm_scale, eps=eps, streams=streams, low=low)
    tiles = -(-rows // 8)
    dq, uq, dname, uname = _names(down, up, "mma")
    generic = bool(dq or uq)
    run = kernel(dname, _DOWN_MMA_Q if generic else _DOWN_MMA, ["HN", "SSP", "NW", "QW", "QS", "QB", "eps", "rows"],
                 ["PART"], header=_AFFINE_HEADERS if generic else QDOT_HEADER + RINV + MMA_HEADER)
    part = run(inputs=[h_new, ssp, norm_scale, down.weight, down.scales, down.biases, eps, count(rows)],
               template=[("S", streams), ("D", dims), ("ND", nd), *dq],
               grid=(-(-nd // 8) * 256, splits, tiles), threadgroup=(256, 1, 1),
               output_shapes=[(splits, rows, nd)], output_dtypes=[mx.float32])[0]
    run = kernel(uname, _UP_MMA_Q if generic else _UP_MMA, ["HN", "SSP", "NW", "PART", "QW", "QS", "QB", "eps", "rows"],
                 ["MIXED", "INJOUT"], header=_AFFINE_HEADERS if generic else QDOT_HEADER + RINV + MMA_HEADER)
    mixed, inject = run(inputs=[h_new, ssp, norm_scale, part, up.weight, up.scales, up.biases, eps, count(rows)],
                        template=[("S", streams), ("D", dims), ("LOW", low), ("ND", nd), ("KS", splits), ("DT", dt),
                                  *uq],
                        grid=(dims // dt * 32 * streams, tiles, 1), threadgroup=(32 * streams, 1, 1),
                        output_shapes=[(rows, dims), (max(rows, 2), streams)],
                        output_dtypes=[mx.bfloat16, mx.bfloat16])
    return mixed, inject


# rows a call takes on the scalar path, which gives each row the MMA path's bits without its 8-row tiles
SCALAR_ROWS = 2


def _project_rows(h_new: mx.array, ssp: mx.array, down: QWeights, up: QWeights, norm_scale: mx.array, *,
                  eps: mx.array, streams: int, low: int) -> tuple[mx.array, mx.array]:
    """``hc_project`` for a few rows through the scalar kernels (same outputs, bit for bit)."""

    rows, wide = h_new.shape
    dims = wide // streams
    splits = wide // 32 // 32
    nd = down.rows
    if dims % 8 or wide % 1024 or 8 * streams * (low // 32) > 1024:
        raise ValueError("hc_project: the scalar path takes D a multiple of 8, S * D of 1024, 8 S LOW / 32 <= 1024")
    dq, uq, dname, uname = _names(down, up, "row")
    generic = bool(dq or uq)
    header = (_AFFINE_HEADERS if generic else QDOT_HEADER + RINV + MMA_HEADER) + _SCALAR_HEADER
    run = kernel(dname, _DOWN_ROW_Q if generic else _DOWN_ROW, ["HN", "SSP", "NW", "QW", "QS", "QB", "eps", "rows"],
                 ["PART"], header=header)
    part = run(inputs=[h_new, ssp, norm_scale, down.weight, down.scales, down.biases, eps, count(rows)],
               template=[("S", streams), ("D", dims), ("ND", nd), *dq],
               grid=(-(-nd // 32) * 1024, splits, rows), threadgroup=(1024, 1, 1),
               output_shapes=[(splits, rows, nd)], output_dtypes=[mx.float32])[0]
    run = kernel(uname, _UP_ROW_Q if generic else _UP_ROW, ["HN", "SSP", "NW", "PART", "QW", "QS", "QB", "eps", "rows"],
                 ["MIXED", "INJOUT"], header=header)
    return tuple(run(inputs=[h_new, ssp, norm_scale, part, up.weight, up.scales, up.biases, eps, count(rows)],
                     template=[("S", streams), ("D", dims), ("LOW", low), ("ND", nd), ("KS", splits), *uq],
                     grid=(dims // 8 * 8 * streams * (low // 32), 1, rows),
                     threadgroup=(8 * streams * (low // 32), 1, 1),
                     output_shapes=[(rows, dims), (max(rows, 2), streams)],
                     output_dtypes=[mx.bfloat16, mx.bfloat16]))


# ---------------------------------------------------------------------------
# R07: M5 Metal 4 (mpp::tensor_ops) Hyper-Connections Kernels
# ---------------------------------------------------------------------------
_MPP_HEADER = r"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
"""

_HC_NORM_XSUM_NONE_256 = r"""
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const int s = int(threadgroup_position_in_grid.x);
  const int r = int(threadgroup_position_in_grid.y);
  const int R = mdims[0];
  constexpr int W = S * D;
  constexpr int P = (D / 64) / 8;
  threadgroup float part[32];

  float hv0[P], hv1[P];
  for (int p = 0; p < P; p++) {
    const int sg_orig = p * 8 + int(sg);
    const int d0 = (sg_orig * 2) * 32 + int(lane);
    const int d1 = (sg_orig * 2 + 1) * 32 + int(lane);
    const int e0 = s * D + d0;
    const int e1 = s * D + d1;
    const float h0 = float(H[size_t(r) * W + e0]);
    const float h1 = float(H[size_t(r) * W + e1]);
    HN[size_t(r) * W + e0] = bfloat(h0);
    HN[size_t(r) * W + e1] = bfloat(h1);
    hv0[p] = h0;
    hv1[p] = h1;
    const float ss = simd_sum(fma(h1, h1, h0 * h0));
    if (lane == 0) part[sg_orig] = ss;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (int i = 0; i < 32; i++) total += part[i];
  const float rinv = metal::rsqrt(total / float(D) + eps[0]);

  for (int p = 0; p < P; p++) {
    const int sg_orig = p * 8 + int(sg);
    const int g0 = sg_orig * 2;
    const int g1 = g0 + 1;
    const int e0 = s * D + g0 * 32 + int(lane);
    const int e1 = s * D + g1 * 32 + int(lane);
    const float nrm0 = float(bfloat((hv0[p] * rinv) * NW[e0]));
    const float nrm1 = float(bfloat((hv1[p] * rinv) * NW[e1]));
    NORMED[size_t(r) * W + e0] = bfloat(nrm0);
    NORMED[size_t(r) * W + e1] = bfloat(nrm1);
    const float gs0 = simd_sum(nrm0);
    const float gs1 = simd_sum(nrm1);
    if (lane == 0) {
      XS[(s * (D / 32) + g0) * R + r] = gs0;
      XS[(s * (D / 32) + g1) * R + r] = gs1;
    }
  }
"""

_HC_NORM_XSUM_PLAIN_256 = r"""
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const int s = int(threadgroup_position_in_grid.x);
  const int r = int(threadgroup_position_in_grid.y);
  const int R = mdims[0];
  constexpr int W = S * D;
  constexpr int P = (D / 64) / 8;
  threadgroup float part[32];

  const float inj = float(INJ[r * S + s]);
  float hv0[P], hv1[P];
  for (int p = 0; p < P; p++) {
    const int sg_orig = p * 8 + int(sg);
    const int d0 = (sg_orig * 2) * 32 + int(lane);
    const int d1 = (sg_orig * 2 + 1) * 32 + int(lane);
    const int e0 = s * D + d0;
    const int e1 = s * D + d1;
    const float br0 = float(BR[size_t(r) * D + d0]);
    const float br1 = float(BR[size_t(r) * D + d1]);
    const float h0 = float(bfloat(float(H[size_t(r) * W + e0]) + float(bfloat(br0 * inj))));
    const float h1 = float(bfloat(float(H[size_t(r) * W + e1]) + float(bfloat(br1 * inj))));
    HN[size_t(r) * W + e0] = bfloat(h0);
    HN[size_t(r) * W + e1] = bfloat(h1);
    hv0[p] = h0;
    hv1[p] = h1;
    const float ss = simd_sum(fma(h1, h1, h0 * h0));
    if (lane == 0) part[sg_orig] = ss;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (int i = 0; i < 32; i++) total += part[i];
  const float rinv = metal::rsqrt(total / float(D) + eps[0]);

  for (int p = 0; p < P; p++) {
    const int sg_orig = p * 8 + int(sg);
    const int g0 = sg_orig * 2;
    const int g1 = g0 + 1;
    const int e0 = s * D + g0 * 32 + int(lane);
    const int e1 = s * D + g1 * 32 + int(lane);
    const float nrm0 = float(bfloat((hv0[p] * rinv) * NW[e0]));
    const float nrm1 = float(bfloat((hv1[p] * rinv) * NW[e1]));
    NORMED[size_t(r) * W + e0] = bfloat(nrm0);
    NORMED[size_t(r) * W + e1] = bfloat(nrm1);
    const float gs0 = simd_sum(nrm0);
    const float gs1 = simd_sum(nrm1);
    if (lane == 0) {
      XS[(s * (D / 32) + g0) * R + r] = gs0;
      XS[(s * (D / 32) + g1) * R + r] = gs1;
    }
  }
"""

_HC_NORM_XSUM_ADD_256 = r"""
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const int s = int(threadgroup_position_in_grid.x);
  const int r = int(threadgroup_position_in_grid.y);
  const int R = mdims[0];
  constexpr int W = S * D;
  constexpr int P = (D / 64) / 8;
  threadgroup float part[32];

  float hv0[P], hv1[P];
  for (int p = 0; p < P; p++) {
    const int sg_orig = p * 8 + int(sg);
    const int d0 = (sg_orig * 2) * 32 + int(lane);
    const int d1 = (sg_orig * 2 + 1) * 32 + int(lane);
    const int e0 = s * D + d0;
    const int e1 = s * D + d1;
    const float h0 = float(bfloat(float(H[size_t(r) * W + e0]) + float(BR[size_t(r) * D + d0])));
    const float h1 = float(bfloat(float(H[size_t(r) * W + e1]) + float(BR[size_t(r) * D + d1])));
    HN[size_t(r) * W + e0] = bfloat(h0);
    HN[size_t(r) * W + e1] = bfloat(h1);
    hv0[p] = h0;
    hv1[p] = h1;
    const float ss = simd_sum(fma(h1, h1, h0 * h0));
    if (lane == 0) part[sg_orig] = ss;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (int i = 0; i < 32; i++) total += part[i];
  const float rinv = metal::rsqrt(total / float(D) + eps[0]);

  for (int p = 0; p < P; p++) {
    const int sg_orig = p * 8 + int(sg);
    const int g0 = sg_orig * 2;
    const int g1 = g0 + 1;
    const int e0 = s * D + g0 * 32 + int(lane);
    const int e1 = s * D + g1 * 32 + int(lane);
    const float nrm0 = float(bfloat((hv0[p] * rinv) * NW[e0]));
    const float nrm1 = float(bfloat((hv1[p] * rinv) * NW[e1]));
    NORMED[size_t(r) * W + e0] = bfloat(nrm0);
    NORMED[size_t(r) * W + e1] = bfloat(nrm1);
    const float gs0 = simd_sum(nrm0);
    const float gs1 = simd_sum(nrm1);
    if (lane == 0) {
      XS[(s * (D / 32) + g0) * R + r] = gs0;
      XS[(s * (D / 32) + g1) * R + r] = gs1;
    }
  }
"""

_HC_NORM_XSUM_GROUPED = r"""
  const uint t = thread_position_in_threadgroup.x;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const int s = int(threadgroup_position_in_grid.x);
  const int r = int(threadgroup_position_in_grid.y);
  const int R = mdims[0];
  constexpr int W = S * D;
  constexpr int NT = D / 256;
  threadgroup float part[NT][8];

  const float inj = float(INJ[r * S + s]);
  const float sg_gate = bsig(float(bfloat(LG[r * NL + NL - 1])));
  float wts_r[TOPK];
  for (int k = 0; k < TOPK; k++) wts_r[k] = WTS[r * TOPK + k];

  float hv_reg[NT];
  for (int j = 0; j < NT; j++) {
    const int d = j * 256 + int(t);
    const int e = s * D + d;
    float routed = 0.0f;
    for (int k = 0; k < TOPK; k++) routed = fma(float(Y[(r * (TOPK + 1) + k) * D + d]), wts_r[k], routed);
    const float shared = float(bfloat(float(Y[(r * (TOPK + 1) + TOPK) * D + d]) * sg_gate));
    const float branch = float(bfloat(float(bfloat(routed)) + shared));
    const float hv = float(bfloat(float(H[size_t(r) * W + e]) + float(bfloat(branch * inj))));
    HN[size_t(r) * W + e] = bfloat(hv);
    hv_reg[j] = hv;
    const float ss = simd_sum(hv * hv);
    if (lane == 0) part[j][sg] = ss;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (int j = 0; j < NT; j++) {
    float bj = 0.0f;
    for (int k = 0; k < 8; k++) bj += part[j][k];
    total += bj;
  }
  const float rinv = metal::rsqrt(total / float(D) + eps[0]);

  for (int j = 0; j < NT; j++) {
    const int grp_local = j * 8 + int(sg);
    const int d = grp_local * 32 + int(lane);
    const int e = s * D + d;
    const float nrm = float(bfloat((hv_reg[j] * rinv) * NW[e]));
    NORMED[size_t(r) * W + e] = bfloat(nrm);
    const float gsum = simd_sum(nrm);
    if (lane == 0) XS[(s * (D / 32) + grp_local) * R + r] = gsum;
  }
"""

_HC_NORM_XSUM_NONE = r"""
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const int s = int(threadgroup_position_in_grid.x);
  const int r = int(threadgroup_position_in_grid.y);
  const int R = mdims[0];
  constexpr int W = S * D;
  constexpr int NSG = TG_THREADS / 32;
  constexpr int GPS = (D / 32) / NSG;
  threadgroup float part[NSG];

  float hv[GPS];
  float ss = 0.0f;
  for (int k = 0; k < GPS; k++) {
    const int d = (int(sg) * GPS + k) * 32 + int(lane);
    const int e = s * D + d;
    const float h = float(H[size_t(r) * W + e]);
    HN[size_t(r) * W + e] = bfloat(h);
    hv[k] = h;
    ss = fma(h, h, ss);
  }
  ss = simd_sum(ss);
  if (lane == 0) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (int i = 0; i < NSG; i++) total += part[i];
  const float rinv = metal::rsqrt(total / float(D) + eps[0]);

  for (int k = 0; k < GPS; k++) {
    const int grp_local = int(sg) * GPS + k;
    const int d = grp_local * 32 + int(lane);
    const int e = s * D + d;
    const float nrm = float(bfloat((hv[k] * rinv) * NW[e]));
    NORMED[size_t(r) * W + e] = bfloat(nrm);
    const float gsum = simd_sum(nrm);
    if (lane == 0) XS[(s * (D / 32) + grp_local) * R + r] = gsum;
  }
"""

_HC_NORM_XSUM_PLAIN = r"""
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const int s = int(threadgroup_position_in_grid.x);
  const int r = int(threadgroup_position_in_grid.y);
  const int R = mdims[0];
  constexpr int W = S * D;
  constexpr int NSG = TG_THREADS / 32;
  constexpr int GPS = (D / 32) / NSG;
  threadgroup float part[NSG];

  const float inj = float(INJ[r * S + s]);
  float hv[GPS];
  float ss = 0.0f;
  for (int k = 0; k < GPS; k++) {
    const int d = (int(sg) * GPS + k) * 32 + int(lane);
    const int e = s * D + d;
    const float br = float(BR[size_t(r) * D + d]);
    const float h = float(bfloat(float(H[size_t(r) * W + e]) + float(bfloat(br * inj))));
    HN[size_t(r) * W + e] = bfloat(h);
    hv[k] = h;
    ss = fma(h, h, ss);
  }
  ss = simd_sum(ss);
  if (lane == 0) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (int i = 0; i < NSG; i++) total += part[i];
  const float rinv = metal::rsqrt(total / float(D) + eps[0]);

  for (int k = 0; k < GPS; k++) {
    const int grp_local = int(sg) * GPS + k;
    const int d = grp_local * 32 + int(lane);
    const int e = s * D + d;
    const float nrm = float(bfloat((hv[k] * rinv) * NW[e]));
    NORMED[size_t(r) * W + e] = bfloat(nrm);
    const float gsum = simd_sum(nrm);
    if (lane == 0) XS[(s * (D / 32) + grp_local) * R + r] = gsum;
  }
"""

_HC_NORMED_XSUM_ONLY = r"""
  const uint lane = thread_index_in_simdgroup;
  const int g = int(threadgroup_position_in_grid.x) * 8 + int(simdgroup_index_in_threadgroup);
  const int r = int(threadgroup_position_in_grid.y);
  const int R = mdims[0];
  constexpr int W = S * D;
  const int e = g * 32 + int(lane);
  const int s = e / D;
  const float ri = stream_rinv(SSP, r, s, D / 256, S, D, eps[0]);
  const float nrm = float(bfloat((float(HN[size_t(r) * W + e]) * ri) * NW[e]));
  NORMED[size_t(r) * W + e] = bfloat(nrm);
  const float gsum = simd_sum(nrm);
  if (lane == 0) XS[g * R + r] = gsum;
"""

_HC_DOWN_M5 = r"""
  const ushort lane = thread_index_in_simdgroup;
  const ushort sg = simdgroup_index_in_threadgroup;
  const short qid = lane >> 2;
  const short fm = (qid & 4) | ((lane >> 1) & 3);
  const short fn = ((qid & 2) | (lane & 1)) * 4;
  const int R = mdims[0];
  constexpr int W = S * D;
  constexpr int KG = W / 32;
  constexpr int NF = NT / 16;
  const int tile_x = int(threadgroup_position_in_grid.x);
  const int n0 = tile_x * NT;
  const int ksplit = int(threadgroup_position_in_grid.y);
  const int rb = int(threadgroup_position_in_grid.z) * 8;
  const int nr = min(8, R - rb);
  constexpr int G_PER_KS = KG / KS;
  const int g_begin = ksplit * G_PER_KS + (int(sg) * G_PER_KS) / SK_IN;
  const int g_end = ksplit * G_PER_KS + ((int(sg) + 1) * G_PER_KS) / SK_IN;

  constexpr auto desc = matmul2d_descriptor(16, NT, 32, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(
      (device bfloat*)NORMED + (int64_t)rb * W, dextents<int32_t, 2>(W, nr));

  float C[NF * 4];
  for (int i = 0; i < NF * 4; i++) C[i] = 0.0f;
  const device uint4* sbv = (const device uint4*)SBt;
  for (int g = g_begin; g < g_end; g++) {
    float s[NF][4], bb[NF][4];
    for (int f = 0; f < NF; f++) {
      const uint4 q = sbv[(g * NPAD + n0 + f * 16 + fn) / 4];
      const vec<bfloat, 8> v = as_type<vec<bfloat, 8>>(q);
      for (int j = 0; j < 4; j++) { s[f][j] = float(v[2 * j]); bb[f][j] = float(v[2 * j + 1]); }
    }
    auto a = tA.slice(g * 32, 0);
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> b(
        (device uchar*)Wq + (int64_t)(tile_x * KG + g) * (NT * 32 / 2), dextents<int32_t, 2>(32, NT));
    auto P = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    op.run(a, b, P);
    const float xs0 = (fm < nr) ? XS[g * R + rb + fm] : 0.0f;
    for (int f = 0; f < NF; f++)
      for (int j = 0; j < 4; j++) {
        C[f * 4 + j] = fma(s[f][j], P[f * 8 + j], fma(bb[f][j], xs0, C[f * 4 + j]));
      }
  }
  threadgroup float part[(SK_IN > 1 ? SK_IN - 1 : 1) * NF * 4 * 32];
  if (SK_IN > 1) {
    if (sg > 0) for (int i = 0; i < NF * 4; i++) part[((sg - 1) * NF * 4 + i) * 32 + lane] = C[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0)
      for (int s2 = 1; s2 < SK_IN; s2++)
        for (int i = 0; i < NF * 4; i++) C[i] += part[((s2 - 1) * NF * 4 + i) * 32 + lane];
  }
  if (sg == 0 && fm < nr) {
    const int m = rb + fm;
    for (int f = 0; f < NF; f++) {
      const int n = n0 + f * 16 + fn;
      for (int j = 0; j < 4; j++) {
        if (n + j < ND) PART[(size_t(ksplit) * R + m) * ND + n + j] = C[f * 4 + j];
      }
    }
  }
"""

_HC_UP_M5 = r"""
  const ushort lane = thread_index_in_simdgroup;
  const ushort s = simdgroup_index_in_threadgroup;
  const uint t = thread_position_in_threadgroup.x;
  const short qid = lane >> 2;
  const short fm = (qid & 4) | ((lane >> 1) & 3);
  const short fn = ((qid & 2) | (lane & 1)) * 4;
  const int R = mdims[0];
  constexpr int W = S * D;
  constexpr int GL = LOW / 32;
  constexpr int NF = NT / 16;
  const int tile_x = int(threadgroup_position_in_grid.x);
  const int d0 = tile_x * NT;
  const int rb = int(threadgroup_position_in_grid.y) * 8;
  const int nr = min(8, R - rb);

  threadgroup bfloat act[8 * LOW];
  threadgroup float xs_up[GL * 8];
  threadgroup float prod[S][8][NT];

  for (int idx = int(t); idx < nr * ND; idx += 32 * S) {
    const int rr = idx / ND, cc = idx % ND;
    float v = 0.0f;
    for (int k = 0; k < KS; k++) v += PART[(size_t(k) * R + rb + rr) * ND + cc];
    const float v4 = float(bfloat(float(bfloat(v)) / float(S)));
    if (cc < LOW) act[rr * LOW + cc] = bfloat(bsilu(v4));
    else if (tile_x == 0) INJOUT[(rb + rr) * S + (cc - LOW)] = bfloat(2.0f * bsig(v4));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int g = int(s); g < GL; g += S) {
    for (int rr = 0; rr < nr; rr++) {
      const float ssum = simd_sum(float(act[rr * LOW + g * 32 + lane]));
      if (lane == 0) xs_up[g * 8 + rr] = ssum;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto desc = matmul2d_descriptor(16, NT, 32, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tA(act, dextents<int32_t, 2>(LOW, nr));

  float C[NF * 4];
  for (int i = 0; i < NF * 4; i++) C[i] = 0.0f;
  const device uint4* sbv = (const device uint4*)SBt;
  const int sb_base = (tile_x * S + int(s)) * GL * (NT / 4);
  const int64_t w_base = (int64_t)(tile_x * S + int(s)) * GL;

  for (int g = 0; g < GL; g++) {
    float sc[NF][4], bb[NF][4];
    for (int f = 0; f < NF; f++) {
      const uint4 q = sbv[sb_base + g * (NT / 4) + (f * 16 + fn) / 4];
      const vec<bfloat, 8> v = as_type<vec<bfloat, 8>>(q);
      for (int j = 0; j < 4; j++) { sc[f][j] = float(v[2 * j]); bb[f][j] = float(v[2 * j + 1]); }
    }
    auto a = tA.slice(g * 32, 0);
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> b(
        (device uchar*)Wq + (w_base + g) * (NT * 32 / 2), dextents<int32_t, 2>(32, NT));
    auto P = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    op.run(a, b, P);
    const float xs0 = (fm < nr) ? xs_up[g * 8 + fm] : 0.0f;
    for (int f = 0; f < NF; f++)
      for (int j = 0; j < 4; j++) {
        C[f * 4 + j] = fma(sc[f][j], P[f * 8 + j], fma(bb[f][j], xs0, C[f * 4 + j]));
      }
  }

  if (fm < nr) {
    const int row_g = rb + fm;
    for (int f = 0; f < NF; f++) {
      for (int j = 0; j < 4; j++) {
        const int col = f * 16 + fn + j;
        const float normed = float(NORMED[size_t(row_g) * W + int(s) * D + d0 + col]);
        prod[s][fm][col] = float(bfloat(bsig(float(bfloat(C[f * 4 + j]))) * normed));
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int idx = int(t); idx < nr * NT; idx += 32 * S) {
    const int rr = idx / NT, col = idx % NT;
    float total = 0.0f;
    for (int ss = 0; ss < S; ss++) total += prod[ss][rr][col];
    MIXED[size_t(rb + rr) * D + d0 + col] = bfloat(total / float(S));
  }
"""

_HC_DOWN_M5_SRAM = r"""
  const ushort lane = thread_index_in_simdgroup;
  const ushort sg = simdgroup_index_in_threadgroup;
  const uint t = thread_position_in_threadgroup.x;
  const short qid = lane >> 2;
  const short fm = (qid & 4) | ((lane >> 1) & 3);
  const short fn = ((qid & 2) | (lane & 1)) * 4;
  const int R = mdims[0];
  constexpr int W = S * D;
  constexpr int KG = W / 32;
  constexpr int NF = NT / 16;
  constexpr int G_PER_KS = KG / KS;
  constexpr int ELEMS = G_PER_KS * 32;
  const int tile_x = int(threadgroup_position_in_grid.x);
  const int n0 = tile_x * NT;
  const int ksplit = int(threadgroup_position_in_grid.y);
  const int rb = int(threadgroup_position_in_grid.z) * 8;
  const int nr = min(8, R - rb);
  const int e0 = ksplit * ELEMS;
  const int stream_id = e0 / D;

  threadgroup bfloat xtile[8 * ELEMS];
  threadgroup float xs_loc[G_PER_KS * 8];
  threadgroup float rinv[8];

  if (int(t) < nr) rinv[t] = stream_rinv(SSP, rb + int(t), stream_id, D / 256, S, D, eps[0]);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int gl = int(sg); gl < G_PER_KS; gl += SK_IN) {
    const int e = e0 + gl * 32 + int(lane);
    const float nw = NW[e];
    for (int rr = 0; rr < nr; rr++) {
      const float nrm = float(bfloat((float(HN[size_t(rb + rr) * W + e]) * rinv[rr]) * nw));
      xtile[rr * ELEMS + gl * 32 + int(lane)] = bfloat(nrm);
      const float gsum = simd_sum(nrm);
      if (lane == 0) xs_loc[gl * 8 + rr] = gsum;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int gl_begin = (int(sg) * G_PER_KS) / SK_IN;
  const int gl_end = ((int(sg) + 1) * G_PER_KS) / SK_IN;
  constexpr auto desc = matmul2d_descriptor(16, NT, 32, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tA(xtile, dextents<int32_t, 2>(ELEMS, nr));

  float C[NF * 4];
  for (int i = 0; i < NF * 4; i++) C[i] = 0.0f;
  const device uint4* sbv = (const device uint4*)SBt;
  for (int gl = gl_begin; gl < gl_end; gl++) {
    const int g = ksplit * G_PER_KS + gl;
    float s[NF][4], bb[NF][4];
    for (int f = 0; f < NF; f++) {
      const uint4 q = sbv[(g * NPAD + n0 + f * 16 + fn) / 4];
      const vec<bfloat, 8> v = as_type<vec<bfloat, 8>>(q);
      for (int j = 0; j < 4; j++) { s[f][j] = float(v[2 * j]); bb[f][j] = float(v[2 * j + 1]); }
    }
    auto a = tA.slice(gl * 32, 0);
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> b(
        (device uchar*)Wq + (int64_t)(tile_x * KG + g) * (NT * 32 / 2), dextents<int32_t, 2>(32, NT));
    auto P = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    op.run(a, b, P);
    const float xs0 = (fm < nr) ? xs_loc[gl * 8 + fm] : 0.0f;
    for (int f = 0; f < NF; f++)
      for (int j = 0; j < 4; j++) {
        C[f * 4 + j] = fma(s[f][j], P[f * 8 + j], fma(bb[f][j], xs0, C[f * 4 + j]));
      }
  }
  threadgroup float part[(SK_IN > 1 ? SK_IN - 1 : 1) * NF * 4 * 32];
  if (SK_IN > 1) {
    if (sg > 0) for (int i = 0; i < NF * 4; i++) part[((sg - 1) * NF * 4 + i) * 32 + lane] = C[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0)
      for (int s2 = 1; s2 < SK_IN; s2++)
        for (int i = 0; i < NF * 4; i++) C[i] += part[((s2 - 1) * NF * 4 + i) * 32 + lane];
  }
  if (sg == 0 && fm < nr) {
    const int m = rb + fm;
    for (int f = 0; f < NF; f++) {
      const int n = n0 + f * 16 + fn;
      for (int j = 0; j < 4; j++) {
        if (n + j < ND) PART[(size_t(ksplit) * R + m) * ND + n + j] = C[f * 4 + j];
      }
    }
  }
"""

_HC_UP_M5_SRAM = r"""
  const ushort lane = thread_index_in_simdgroup;
  const ushort s = simdgroup_index_in_threadgroup;
  const uint t = thread_position_in_threadgroup.x;
  const short qid = lane >> 2;
  const short fm = (qid & 4) | ((lane >> 1) & 3);
  const short fn = ((qid & 2) | (lane & 1)) * 4;
  const int R = mdims[0];
  constexpr int W = S * D;
  constexpr int GL = LOW / 32;
  constexpr int NF = NT / 16;
  const int tile_x = int(threadgroup_position_in_grid.x);
  const int d0 = tile_x * NT;
  const int rb = int(threadgroup_position_in_grid.y) * 8;
  const int nr = min(8, R - rb);

  threadgroup bfloat act[8 * LOW];
  threadgroup float xs_up[GL * 8];
  threadgroup float rinv[8 * S];
  threadgroup float prod[S][8][NT];

  if (int(t) < nr * S) rinv[t] = stream_rinv(SSP, rb + int(t) / S, int(t) % S, D / 256, S, D, eps[0]);
  for (int idx = int(t); idx < nr * ND; idx += 32 * S) {
    const int rr = idx / ND, cc = idx % ND;
    float v = 0.0f;
    for (int k = 0; k < KS; k++) v += PART[(size_t(k) * R + rb + rr) * ND + cc];
    const float v4 = float(bfloat(float(bfloat(v)) / float(S)));
    if (cc < LOW) act[rr * LOW + cc] = bfloat(bsilu(v4));
    else if (tile_x == 0) INJOUT[(rb + rr) * S + (cc - LOW)] = bfloat(2.0f * bsig(v4));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int g = int(s); g < GL; g += S) {
    for (int rr = 0; rr < nr; rr++) {
      const float ssum = simd_sum(float(act[rr * LOW + g * 32 + lane]));
      if (lane == 0) xs_up[g * 8 + rr] = ssum;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto desc = matmul2d_descriptor(16, NT, 32, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tA(act, dextents<int32_t, 2>(LOW, nr));

  float C[NF * 4];
  for (int i = 0; i < NF * 4; i++) C[i] = 0.0f;
  const device uint4* sbv = (const device uint4*)SBt;
  const int sb_base = (tile_x * S + int(s)) * GL * (NT / 4);
  const int64_t w_base = (int64_t)(tile_x * S + int(s)) * GL;

  for (int g = 0; g < GL; g++) {
    float sc[NF][4], bb[NF][4];
    for (int f = 0; f < NF; f++) {
      const uint4 q = sbv[sb_base + g * (NT / 4) + (f * 16 + fn) / 4];
      const vec<bfloat, 8> v = as_type<vec<bfloat, 8>>(q);
      for (int j = 0; j < 4; j++) { sc[f][j] = float(v[2 * j]); bb[f][j] = float(v[2 * j + 1]); }
    }
    auto a = tA.slice(g * 32, 0);
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> b(
        (device uchar*)Wq + (w_base + g) * (NT * 32 / 2), dextents<int32_t, 2>(32, NT));
    auto P = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    op.run(a, b, P);
    const float xs0 = (fm < nr) ? xs_up[g * 8 + fm] : 0.0f;
    for (int f = 0; f < NF; f++)
      for (int j = 0; j < 4; j++) {
        C[f * 4 + j] = fma(sc[f][j], P[f * 8 + j], fma(bb[f][j], xs0, C[f * 4 + j]));
      }
  }

  if (fm < nr) {
    const int row_g = rb + fm;
    const float ri = rinv[fm * S + int(s)];
    for (int f = 0; f < NF; f++) {
      for (int j = 0; j < 4; j++) {
        const int col = f * 16 + fn + j;
        const int o = int(s) * D + d0 + col;
        const float normed = float(bfloat((float(HN[size_t(row_g) * W + o]) * ri) * NW[o]));
        prod[s][fm][col] = float(bfloat(bsig(float(bfloat(C[f * 4 + j]))) * normed));
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int idx = int(t); idx < nr * NT; idx += 32 * S) {
    const int rr = idx / NT, col = idx % NT;
    float total = 0.0f;
    for (int ss = 0; ss < S; ss++) total += prod[ss][rr][col];
    MIXED[size_t(rb + rr) * D + d0 + col] = bfloat(total / float(S));
  }
"""


_UP_NT_BY_ID: dict[int, int] = {}
_R07_HC_M5 = os.environ.get("R07_HC_M5", "1")
_R07_HC_KS = os.environ.get("R07_HC_KS", "")
_Q2_HC_OPT = os.environ.get("Q2_HC_OPT", "1") != "0"
_Q2_HC_UP_NT64 = os.environ.get("Q2_HC_UP_NT64", "1") != "0"


def pack_m5(down: QWeights, up: QWeights, *, streams: int, low: int, nt: int = 32) -> tuple[mx.array, mx.array, int, mx.array, mx.array]:
    """Pre-tile 4-bit g32 HC down & up weights for M5 Metal 4 mpp::tensor_ops."""

    from tensorfold.kernels.qwen.dense.v1 import lane_qmm

    dims = down.cols // streams
    npad = -(-down.rows // nt) * nt
    pad = npad - down.rows
    dw, ds, db = down.weight, down.scales, down.biases
    if pad > 0:
        dw = mx.concatenate([dw, mx.zeros((pad, dw.shape[1]), dtype=dw.dtype)], axis=0)
        ds = mx.concatenate([ds, mx.zeros((pad, ds.shape[1]), dtype=ds.dtype)], axis=0)
        db = mx.concatenate([db, mx.zeros((pad, db.shape[1]), dtype=db.dtype)], axis=0)
    dw_t = lane_qmm.tile_weight(dw, nt, 32, bits=4)
    dsbt = lane_qmm.pack_scales(ds, db)
    gl = low // 32
    q2_up_nt = 64 if (_Q2_HC_OPT and _Q2_HC_UP_NT64 and dims % 64 == 0) else nt
    uw = up.weight.reshape(streams, dims // q2_up_nt, q2_up_nt, gl, 4).transpose(1, 0, 3, 2, 4)
    uw_t = mx.contiguous(uw.reshape(-1))
    us = up.scales.reshape(streams, dims // q2_up_nt, q2_up_nt, gl).transpose(1, 0, 3, 2)
    ub = up.biases.reshape(streams, dims // q2_up_nt, q2_up_nt, gl).transpose(1, 0, 3, 2)
    usbt = mx.contiguous(mx.stack([us, ub], axis=-1).astype(mx.bfloat16))
    mx.eval(dw_t, dsbt, uw_t, usbt)
    _UP_NT_BY_ID[id(uw_t)] = q2_up_nt
    return dw_t, dsbt, npad, uw_t, usbt


def hc_m5(h: mx.array, m5_packed: tuple[mx.array, mx.array, int, mx.array, mx.array], norm_scale: mx.array, *,
          eps: mx.array, streams: int, low: int, nd: int, write_back: str = "none",
          branch: tuple[mx.array, ...] = (), inject: mx.array | None = None, sram: bool = False
          ) -> tuple[mx.array, mx.array, mx.array]:
    """Full hyper-connection (norm + down + up) on M5 Metal 4 mpp::tensor_ops (100% row-invariant)."""

    rows, wide = h.shape
    dims = wide // streams
    dw_t, dsbt, npad, uw_t, usbt = m5_packed
    nt = 32
    nt_up = _UP_NT_BY_ID.get(id(uw_t), nt)
    q2_opt = _Q2_HC_OPT
    mode = _R07_HC_M5
    use_sram = sram or (mode == "hybrid" and write_back == "grouped")
    ks = wide // 1024 if use_sram else (int(_R07_HC_KS) if _R07_HC_KS else wide // 1024)
    sk_in = 4
    tiles = -(-rows // 8)
    md = count(rows)

    if use_sram:
        hn, ssp = hc_norm(h, streams=streams, write_back=write_back, branch=branch, inject=inject)
        down_k = kernel("r07_hc_down_m5_sram", _HC_DOWN_M5_SRAM,
                        ["HN", "SSP", "NW", "Wq", "SBt", "eps", "mdims"], ["PART"],
                        header=_MPP_HEADER + QDOT_HEADER + RINV)
        part = down_k(inputs=[hn, ssp, norm_scale, dw_t, dsbt, eps, md],
                      template=[("S", streams), ("D", dims), ("ND", nd), ("NPAD", npad), ("NT", nt),
                                ("KS", ks), ("SK_IN", sk_in)],
                      grid=((npad // nt) * 32 * sk_in, ks, tiles), threadgroup=(32 * sk_in, 1, 1),
                      output_shapes=[(ks, rows, nd)], output_dtypes=[mx.float32])[0]
        up_k = kernel("r07_hc_up_m5_sram", _HC_UP_M5_SRAM,
                      ["HN", "SSP", "NW", "PART", "Wq", "SBt", "eps", "mdims"], ["MIXED", "INJOUT"],
                      header=_MPP_HEADER + QDOT_HEADER + RINV)
        mixed, gates = up_k(inputs=[hn, ssp, norm_scale, part, uw_t, usbt, eps, md],
                            template=[("S", streams), ("D", dims), ("LOW", low), ("ND", nd), ("KS", ks), ("NT", nt_up)],
                            grid=((dims // nt_up) * 32 * streams, tiles, 1), threadgroup=(32 * streams, 1, 1),
                            output_shapes=[(rows, dims), (max(rows, 2), streams)],
                            output_dtypes=[mx.bfloat16, mx.bfloat16])
        return hn, mixed, gates

    if write_back == "none":
        if q2_opt:
            nk = kernel("q2_hc_norm_xs_none_256", _HC_NORM_XSUM_NONE_256,
                        ["H", "NW", "eps", "mdims"], ["HN", "NORMED", "XS"])
            hn, normed, xs = nk(inputs=[h, norm_scale, eps, md],
                                template=[("S", streams), ("D", dims)],
                                grid=(streams * 256, rows, 1), threadgroup=(256, 1, 1),
                                output_shapes=[(rows, wide), (rows, wide), (wide // 32, rows)],
                                output_dtypes=[mx.bfloat16, mx.bfloat16, mx.float32])
        else:
            nk = kernel("r07_hc_norm_xs_none", _HC_NORM_XSUM_NONE, ["H", "NW", "eps", "mdims"], ["HN", "NORMED", "XS"])
            hn, normed, xs = nk(inputs=[h, norm_scale, eps, md],
                                template=[("S", streams), ("D", dims), ("TG_THREADS", 1024)],
                                grid=(streams * 1024, rows, 1), threadgroup=(1024, 1, 1),
                                output_shapes=[(rows, wide), (rows, wide), (wide // 32, rows)],
                                output_dtypes=[mx.bfloat16, mx.bfloat16, mx.float32])
    elif write_back == "add_broadcast":
        nk = kernel("q2_hc_norm_xs_add_256", _HC_NORM_XSUM_ADD_256,
                    ["H", "BR", "NW", "eps", "mdims"], ["HN", "NORMED", "XS"])
        hn, normed, xs = nk(inputs=[h, branch[0], norm_scale, eps, md],
                            template=[("S", streams), ("D", dims)],
                            grid=(streams * 256, rows, 1), threadgroup=(256, 1, 1),
                            output_shapes=[(rows, wide), (rows, wide), (wide // 32, rows)],
                            output_dtypes=[mx.bfloat16, mx.bfloat16, mx.float32])
    elif write_back == "plain":
        if q2_opt:
            nk = kernel("q2_hc_norm_xs_plain_256", _HC_NORM_XSUM_PLAIN_256,
                        ["H", "INJ", "BR", "NW", "eps", "mdims"], ["HN", "NORMED", "XS"])
            hn, normed, xs = nk(inputs=[h, inject, branch[0], norm_scale, eps, md],
                                template=[("S", streams), ("D", dims)],
                                grid=(streams * 256, rows, 1), threadgroup=(256, 1, 1),
                                output_shapes=[(rows, wide), (rows, wide), (wide // 32, rows)],
                                output_dtypes=[mx.bfloat16, mx.bfloat16, mx.float32])
        else:
            nk = kernel("r07_hc_norm_xs_plain", _HC_NORM_XSUM_PLAIN,
                        ["H", "INJ", "BR", "NW", "eps", "mdims"], ["HN", "NORMED", "XS"])
            hn, normed, xs = nk(inputs=[h, inject, branch[0], norm_scale, eps, md],
                                template=[("S", streams), ("D", dims), ("TG_THREADS", 1024)],
                                grid=(streams * 1024, rows, 1), threadgroup=(1024, 1, 1),
                                output_shapes=[(rows, wide), (rows, wide), (wide // 32, rows)],
                                output_dtypes=[mx.bfloat16, mx.bfloat16, mx.float32])
    else:
        if q2_opt:
            y, weights, logits = branch
            nk = kernel("q2_hc_norm_xs_grouped", _HC_NORM_XSUM_GROUPED,
                        ["H", "INJ", "Y", "WTS", "LG", "NW", "eps", "mdims"], ["HN", "NORMED", "XS"],
                        header=QDOT_HEADER)
            hn, normed, xs = nk(
                inputs=[h, inject, y, weights, logits, norm_scale, eps, md],
                template=[("S", streams), ("D", dims), ("TOPK", int(weights.shape[-1])), ("NL", int(logits.shape[-1]))],
                grid=(streams * 256, rows, 1), threadgroup=(256, 1, 1),
                output_shapes=[(rows, wide), (rows, wide), (wide // 32, rows)],
                output_dtypes=[mx.bfloat16, mx.bfloat16, mx.float32])
        else:
            # grouped (MoE): compute MoE branch ONCE across all streams via hc_norm, then fast zero-barrier normed+xsum!
            hn, ssp = hc_norm(h, streams=streams, write_back=write_back, branch=branch, inject=inject)
            nxk = kernel("r07_hc_normed_xs_only", _HC_NORMED_XSUM_ONLY,
                         ["HN", "SSP", "NW", "eps", "mdims"], ["NORMED", "XS"], header=QDOT_HEADER + RINV)
            normed, xs = nxk(inputs=[hn, ssp, norm_scale, eps, md], template=[("S", streams), ("D", dims)],
                             grid=((wide // 32 // 8) * 256, rows, 1), threadgroup=(256, 1, 1),
                             output_shapes=[(rows, wide), (wide // 32, rows)],
                             output_dtypes=[mx.bfloat16, mx.float32])

    down_k = kernel("r07_hc_down_m5", _HC_DOWN_M5, ["NORMED", "XS", "Wq", "SBt", "mdims"], ["PART"],
                    header=_MPP_HEADER)
    part = down_k(inputs=[normed, xs, dw_t, dsbt, md],
                  template=[("S", streams), ("D", dims), ("ND", nd), ("NPAD", npad), ("NT", nt),
                            ("KS", ks), ("SK_IN", sk_in)],
                  grid=((npad // nt) * 32 * sk_in, ks, tiles), threadgroup=(32 * sk_in, 1, 1),
                  output_shapes=[(ks, rows, nd)], output_dtypes=[mx.float32])[0]
    up_k = kernel("r07_hc_up_m5", _HC_UP_M5, ["NORMED", "PART", "Wq", "SBt", "mdims"], ["MIXED", "INJOUT"],
                  header=_MPP_HEADER + QDOT_HEADER)
    mixed, gates = up_k(inputs=[normed, part, uw_t, usbt, md],
                        template=[("S", streams), ("D", dims), ("LOW", low), ("ND", nd), ("KS", ks), ("NT", nt_up)],
                        grid=((dims // nt_up) * 32 * streams, tiles, 1), threadgroup=(32 * streams, 1, 1),
                        output_shapes=[(rows, dims), (max(rows, 2), streams)],
                        output_dtypes=[mx.bfloat16, mx.bfloat16])
    return hn, mixed, gates
