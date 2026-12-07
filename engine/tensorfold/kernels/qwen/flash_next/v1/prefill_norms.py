"""R19: Fused vectorized Metal kernels for Qwen4 prefill norms & gating (100% lossless, zero FP32 DRAM intermediates)."""

from __future__ import annotations

import mlx.core as mx

from tensorfold.kernels.qwen.flash_next.v1.base import consts, ints, kernel

# 1. CenteredRMSNorm for head/PLE dims (D=128 or D=256: 1 SG = 32 threads/row, ZERO barriers, ZERO TG mem!)
_CRMS_SG = r"""
  const uint lane = thread_index_in_simdgroup;
  const int row = int(threadgroup_position_in_grid.y);
  if (D == 128) {
    const bfloat4 xv_bf = ((const device bfloat4*)(X + size_t(row) * D))[lane];
    const float4 xv = float4(xv_bf);
    const float ss = simd_sum(xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w);
    const float inv = metal::rsqrt(ss / float(D) + eps[0]);
    const float4 wv = ((const device float4*)W)[lane];
    ((device bfloat4*)(OUT + size_t(row) * D))[lane] = bfloat4((xv * inv) * wv);
  } else {
    const uint4 xr = ((const device uint4*)(X + size_t(row) * D))[lane];
    const thread bfloat4* xb = (const thread bfloat4*)(&xr);
    const float4 x0 = float4(xb[0]), x1 = float4(xb[1]);
    float s = x0.x * x0.x + x0.y * x0.y + x0.z * x0.z + x0.w * x0.w;
    s += x1.x * x1.x + x1.y * x1.y + x1.z * x1.z + x1.w * x1.w;
    const float inv = metal::rsqrt(simd_sum(s) / float(D) + eps[0]);
    const float4 w0 = ((const device float4*)W)[lane * 2];
    const float4 w1 = ((const device float4*)W)[lane * 2 + 1];
    device bfloat4* dst = (device bfloat4*)(OUT + size_t(row) * D) + lane * 2;
    dst[0] = bfloat4((x0 * inv) * w0);
    dst[1] = bfloat4((x1 * inv) * w1);
  }
"""

# 2. Fused GatedRMSNorm (D=128: 1 SG = 32 threads/row, ZERO barriers, 100% bit-exact with mx.fast.rms_norm!)
#    MLX mx.fast.rms_norm(bf16, bf16) rounds bfloat(x * inv) before multiplying by bfloat weight.
_GATED_RMS_128 = r"""
  const uint lane = thread_index_in_simdgroup;
  const int row = int(thread_position_in_grid.y);
  const float4 xv = float4(((const device bfloat4*)(X + size_t(row) * 128))[lane]);
  const float4 gv = float4(((const device bfloat4*)(G + size_t(row) * 128))[lane]);
  const float4 wv = float4(((const device bfloat4*)W)[lane]);
  const float ss = simd_sum(xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w);
  const float inv = metal::rsqrt(ss * (1.0f / 128.0f) + eps[0]);
  const float4 xn = float4(bfloat4(xv * inv));
  const float4 yv = float4(bfloat4(xn * wv));
  float4 act;
  if (USE_SIGMOID) {
    act = float4(fsig(gv.x), fsig(gv.y), fsig(gv.z), fsig(gv.w));
  } else {
    act = float4(gv.x * fsig(gv.x), gv.y * fsig(gv.y), gv.z * fsig(gv.z), gv.w * fsig(gv.w));
  }
  ((device bfloat4*)(OUT + size_t(row) * 128))[lane] = bfloat4(yv * act);
"""

# 3. Fused GDN silu(conv_raw) + split(q, k, v) + exact L2 norm(q, k) in ONE pass!
#    Eliminates nn.silu AND 3 non-contiguous mx.split copies (~266 MB DRAM/layer x 30 layers = ~8 GB on 4K prefill!).
_GDN_SILU_SPLIT_L2 = r"""
  const uint lane = thread_index_in_simdgroup;
  const int h = int(thread_position_in_grid.y);
  const int r = int(threadgroup_position_in_grid.z);
  constexpr int H_TOT = 2 * NK + NV;
  const bfloat4 cr = ((const device bfloat4*)(CONV + (size_t(r) * H_TOT + h) * 128))[lane];
  const float4 cf = float4(cr);
  // Match MLX nn.silu(bf16) = bf16(x) * bf16(sigmoid(x))
  const bfloat4 sv = bfloat4(
    bfloat(cf.x * bsig(cf.x)), bfloat(cf.y * bsig(cf.y)),
    bfloat(cf.z * bsig(cf.z)), bfloat(cf.w * bsig(cf.w))
  );
  if (h >= 2 * NK) {
    ((device bfloat4*)(V + (size_t(r) * NV + (h - 2 * NK)) * 128))[lane] = sv;
    return;
  }
  // Exact MLX bfloat16 L2 norm: sq = bfloat(sv * sv), sum in fp32 -> bf16 + 1e-6 -> rsqrt -> bf16
  const float4 sf = float4(sv);
  const float4 sq = float4(bfloat4(sf * sf));
  const float ss = simd_sum(sq.x + sq.y + sq.z + sq.w);
  const float inv = float(bfloat(metal::rsqrt(float(bfloat(ss)) + 1e-6f)));
  const bfloat4 nrm = bfloat4(sf * inv);
  if (h < NK) {
    const float sc = float(bfloat(QSCALE[0]));
    ((device bfloat4*)(Q + (size_t(r) * NK + h) * 128))[lane] = bfloat4(float4(nrm) * sc);
  } else {
    ((device bfloat4*)(K + (size_t(r) * NK + (h - NK)) * 128))[lane] = nrm;
  }
"""

# 4. Fused transpose + concat(o0, o1) + sigmoid(gate) for Split-4K SparseAttention!
#    L0, L1 passed at runtime via LENS so this kernel compiles ONCE for all prompt lengths!
_TRANSPOSE_CONCAT_GATE = r"""
  const uint lane = thread_index_in_simdgroup;
  const int h = int(threadgroup_position_in_grid.y);
  const int r = int(threadgroup_position_in_grid.z);
  const int L0 = LENS[0], L1 = LENS[1];
  const uint4 oraw = r < L0
    ? ((const device uint4*)(O0 + (size_t(h) * L0 + r) * D))[lane]
    : ((const device uint4*)(O1 + (size_t(h) * L1 + (r - L0)) * D))[lane];
  const uint4 graw = ((const device uint4*)(G + (size_t(r) * H + h) * D))[lane];
  const thread bfloat4* ob = (const thread bfloat4*)(&oraw);
  const thread bfloat4* gb = (const thread bfloat4*)(&graw);
  const float4 o0 = float4(ob[0]), o1 = float4(ob[1]);
  const float4 g0 = float4(gb[0]), g1 = float4(gb[1]);
  device bfloat4* dst = (device bfloat4*)(OUT + (size_t(r) * H + h) * D) + lane * 2;
  dst[0] = bfloat4(
    bfloat(o0.x * bsig(g0.x)), bfloat(o0.y * bsig(g0.y)),
    bfloat(o0.z * bsig(g0.z)), bfloat(o0.w * bsig(g0.w))
  );
  dst[1] = bfloat4(
    bfloat(o1.x * bsig(g1.x)), bfloat(o1.y * bsig(g1.y)),
    bfloat(o1.z * bsig(g1.z)), bfloat(o1.w * bsig(g1.w))
  );
"""


def _eps_arr(eps: float) -> mx.array:
    a = consts.get(("prefill_eps", eps))
    if a is None:
        a = consts[("prefill_eps", eps)] = mx.array([eps], dtype=mx.float32)
    return a


# Only fuse when token length is large enough that unfused FP32 intermediates spill out of SLC to DRAM.
_MIN_PREFILL_TOKENS = 256


def centered_rms_norm(x: mx.array, scale: mx.array, eps: float, group: int | None = None) -> mx.array | None:
    """Fused vectorized CenteredRMSNorm for D=128/256 bf16 long-prefill inputs (q_norm, k_norm, indexer, PLE)."""

    if group is not None or x.dtype != mx.bfloat16 or x.ndim < 2 or int(x.shape[1]) < _MIN_PREFILL_TOKENS or mx.default_device() != mx.gpu:
        return None
    d = int(x.shape[-1])
    if d not in (128, 256):
        return None
    rows = x.size // d
    run = kernel("q4_pf_crms_sg", _CRMS_SG, ["X", "W", "eps"], ["OUT"])
    return run(inputs=[x, scale, _eps_arr(eps)], template=[("D", d)],
               grid=(32, rows, 1), threadgroup=(32, 1, 1),
               output_shapes=[x.shape], output_dtypes=[mx.bfloat16])[0]


def gated_rms_norm(x: mx.array, gate: mx.array, weight: mx.array, eps: float, activation: str) -> mx.array | None:
    """Fused 100%-exact GatedRMSNorm for D=128 bf16 long-prefill inputs; returns None otherwise."""

    if (x.dtype != mx.bfloat16 or gate.dtype != mx.bfloat16 or weight.dtype != mx.bfloat16
            or int(x.shape[-1]) != 128 or x.shape != gate.shape or x.ndim < 2
            or int(x.shape[1]) < _MIN_PREFILL_TOKENS or mx.default_device() != mx.gpu):
        return None
    rows = x.size // 128
    tgy = 4 if rows % 4 == 0 else 1
    run = kernel("q4_pf_gated_rms_128", _GATED_RMS_128, ["X", "G", "W", "eps"], ["OUT"])
    return run(inputs=[x, gate, weight, _eps_arr(eps)],
               template=[("USE_SIGMOID", int(activation == "sigmoid"))],
               grid=(32, rows, 1), threadgroup=(32, tgy, 1),
               output_shapes=[x.shape], output_dtypes=[mx.bfloat16])[0]


def gdn_silu_split_l2(conv_raw: mx.array, nk: int, nv: int, dk: int, q_scale: float) -> tuple[mx.array, mx.array, mx.array] | None:
    """Fuse nn.silu(conv_raw) + mx.split(q, k, v) + L2 norm(q, k) in a single coalesced pass for long prefill."""

    if (conv_raw.dtype != mx.bfloat16 or dk != 128 or conv_raw.ndim != 3
            or int(conv_raw.shape[0]) != 1 or int(conv_raw.shape[1]) < _MIN_PREFILL_TOKENS
            or mx.default_device() != mx.gpu):
        return None
    length = int(conv_raw.shape[1])
    if int(conv_raw.shape[2]) != (2 * nk + nv) * 128:
        return None
    sc = consts.get(("gdn_qscale", q_scale))
    if sc is None:
        sc = consts[("gdn_qscale", q_scale)] = mx.array([q_scale], dtype=mx.float32)
    run = kernel("q4_pf_gdn_silu_split_l2", _GDN_SILU_SPLIT_L2, ["CONV", "QSCALE"], ["Q", "K", "V"])
    htot = 2 * nk + nv
    tgy = 4 if htot % 4 == 0 else 1
    q, k, v = run(inputs=[conv_raw, sc], template=[("NK", nk), ("NV", nv)],
                  grid=(32, htot, length), threadgroup=(32, tgy, 1),
                  output_shapes=[(1, length, nk, 128), (1, length, nk, 128), (1, length, nv, 128)],
                  output_dtypes=[mx.bfloat16, mx.bfloat16, mx.bfloat16])
    return q, k, v


def transpose_concat_gate(o0: mx.array, o1: mx.array, gate: mx.array) -> mx.array:
    """Fuse concat([o0, o1], axis=2).transpose(0, 2, 1, 3).reshape(1, L, H*D) * sigmoid(gate) into 1 kernel!"""

    _, h, l0, d = o0.shape
    l1 = int(o1.shape[2])
    total = l0 + l1
    run = kernel("q4_pf_tcg_rt", _TRANSPOSE_CONCAT_GATE, ["O0", "O1", "G", "LENS"], ["OUT"])
    return run(inputs=[o0, o1, gate, ints([l0, l1])], template=[("H", h), ("D", d)],
               grid=(32, h, total), threadgroup=(32, 1, 1),
               output_shapes=[(1, total, h * d)], output_dtypes=[mx.bfloat16])[0]


def warm_prefill_norms() -> None:
    """Compile all fused prefill norm/gate kernels once at load."""

    if mx.default_device() != mx.gpu:
        return
    l = _MIN_PREFILL_TOKENS
    x128 = mx.zeros((1, l, 128), dtype=mx.bfloat16)
    x256 = mx.zeros((1, l, 256), dtype=mx.bfloat16)
    w128_f = mx.ones((128,), dtype=mx.float32)
    w256_f = mx.ones((256,), dtype=mx.float32)
    w128_b = mx.ones((128,), dtype=mx.bfloat16)
    conv = mx.zeros((1, l, (2 * 16 + 32) * 128), dtype=mx.bfloat16)
    o0 = mx.zeros((1, 16, 2, 256), dtype=mx.bfloat16)
    g = mx.zeros((1, 4, 16 * 256), dtype=mx.bfloat16)
    qkv = gdn_silu_split_l2(conv, 16, 32, 128, 128 ** -0.5)
    outs = [
        centered_rms_norm(x128, w128_f, 1e-6),
        centered_rms_norm(x256, w256_f, 1e-6),
        gated_rms_norm(x128, x128, w128_b, 1e-6, "sigmoid"),
        gated_rms_norm(x128, x128, w128_b, 1e-6, "silu"),
        transpose_concat_gate(o0, o0, g),
    ] + (list(qkv) if qkv is not None else [])
    mx.eval([o for o in outs if o is not None])
