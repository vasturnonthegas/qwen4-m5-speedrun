"""A prompt chunk's forward: the reference blocks with hyper-connections in the fused decode's arithmetic."""

from __future__ import annotations

import os
from typing import Any

import mlx.core as mx
import numpy as np

from tensorfold.kernels.qwen.flash_next.v1 import base
from tensorfold.kernels.qwen.flash_next.v1.hc import RINV, hc_norm

_HC_NORMED = r"""
  // Thread (v, r): 8 elements [8v..8v+7] of row r's streams via uint4/bfloat4: exact kernels.hc_project normed input.
  const int v = int(thread_position_in_grid.x);
  const int r = int(thread_position_in_grid.y);
  constexpr int W = S * D;
  constexpr int WV = W / 8;
  const int e = v * 8;
  const float rv = stream_rinv(SSP, r, e / D, D / 256, S, D, eps[0]);
  const uint4 hr = ((const device uint4*)HN)[size_t(r) * WV + v];
  const thread bfloat4* hb = (const thread bfloat4*)(&hr);
  const float4 w0 = ((const device float4*)NW)[v * 2];
  const float4 w1 = ((const device float4*)NW)[v * 2 + 1];
  device bfloat4* dst = (device bfloat4*)(NORMED + size_t(r) * W + e);
  dst[0] = bfloat4((float4(hb[0]) * rv) * w0);
  dst[1] = bfloat4((float4(hb[1]) * rv) * w1);
"""

_HC_ACT = r"""
  // Thread (c, r): output c of the down + inject rows, / S, then SiLU (c < LOW) or the gate 2 sigmoid (hc_project's).
  const int c = int(thread_position_in_grid.x);
  const int r = int(thread_position_in_grid.y);
  const float v4 = float(bfloat(float(DN[size_t(r) * ND + c]) / float(S)));
  if (c < LOW) ACT[size_t(r) * LOW + c] = bfloat(bsilu(v4));
  else INJ[size_t(r) * S + (c - LOW)] = bfloat(2.0f * bsig(v4));
"""

_HC_MIX = r"""
  // Thread (v, r): 8 dims [8v..8v+7] of row r's block input via uint4/bfloat4: mean over streams of bf16(sig(up)*normed).
  const int v = int(thread_position_in_grid.x);
  const int r = int(thread_position_in_grid.y);
  constexpr int W = S * D;
  constexpr int DV = D / 8;
  constexpr int WV = W / 8;
  float4 t0 = float4(0.0f), t1 = float4(0.0f);
  for (int s = 0; s < S; s++) {
    const size_t idx = size_t(r) * WV + s * DV + v;
    const uint4 ur = ((const device uint4*)UP)[idx];
    const uint4 nr = ((const device uint4*)NORMED)[idx];
    const thread bfloat4* ub = (const thread bfloat4*)(&ur);
    const thread bfloat4* nb = (const thread bfloat4*)(&nr);
    const float4 u0 = float4(ub[0]), u1 = float4(ub[1]);
    const float4 n0 = float4(nb[0]), n1 = float4(nb[1]);
    t0.x += float(bfloat(bsig(u0.x) * n0.x));
    t0.y += float(bfloat(bsig(u0.y) * n0.y));
    t0.z += float(bfloat(bsig(u0.z) * n0.z));
    t0.w += float(bfloat(bsig(u0.w) * n0.w));
    t1.x += float(bfloat(bsig(u1.x) * n1.x));
    t1.y += float(bfloat(bsig(u1.y) * n1.y));
    t1.z += float(bfloat(bsig(u1.z) * n1.z));
    t1.w += float(bfloat(bsig(u1.w) * n1.w));
  }
  const float invS = 1.0f / float(S);
  device bfloat4* dst = (device bfloat4*)(MIXED + size_t(r) * D + v * 8);
  dst[0] = bfloat4(t0 * invS);
  dst[1] = bfloat4(t1 * invS);
"""

_HEADER = base.QDOT_HEADER + RINV

_Q2_HC_OPT = os.environ.get("Q2_HC_OPT", "1") != "0"

_HC_NORM_NORMED_NONE_256 = r"""
  const uint t = thread_position_in_threadgroup.x;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const int s = int(threadgroup_position_in_grid.x);
  const int r = int(threadgroup_position_in_grid.y);
  constexpr int W = S * D;
  constexpr int NT = D / 256;
  threadgroup float part[NT][8];

  float hv_reg[NT];
  for (int j = 0; j < NT; j++) {
    const int d = j * 256 + int(t);
    const int e = s * D + d;
    const float hv = float(H[size_t(r) * W + e]);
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
    const int d = j * 256 + int(t);
    const int e = s * D + d;
    NORMED[size_t(r) * W + e] = bfloat((hv_reg[j] * rinv) * NW[e]);
  }
"""

_HC_NORM_NORMED_PLAIN_256 = r"""
  const uint t = thread_position_in_threadgroup.x;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const int s = int(threadgroup_position_in_grid.x);
  const int r = int(threadgroup_position_in_grid.y);
  constexpr int W = S * D;
  constexpr int NT = D / 256;
  threadgroup float part[NT][8];

  const float inj = float(INJ[r * S + s]);
  float hv_reg[NT];
  for (int j = 0; j < NT; j++) {
    const int d = j * 256 + int(t);
    const int e = s * D + d;
    const float branch = float(BR[size_t(r) * D + d]);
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
    const int d = j * 256 + int(t);
    const int e = s * D + d;
    NORMED[size_t(r) * W + e] = bfloat((hv_reg[j] * rinv) * NW[e]);
  }
"""


def _qmm(x: mx.array, w: Any) -> mx.array:
    from tensorfold.kernels.qwen.flash_next.v1 import prefill_mm

    return prefill_mm.matmul(x, w.weight, w.scales, w.biases, group=w.group, bits=w.bits)


def hyper_connection(hc: Any, h: mx.array, pending: tuple[mx.array, mx.array] | None, *, streams: int,
                     eps: mx.array) -> tuple[mx.array, mx.array, mx.array | None]:
    """h [R, S*D] and the pending (branch, inject gates) or None -> (h written back, block input, inject gates)."""

    rows, wide = h.shape
    dims = wide // streams
    if _Q2_HC_OPT and dims % 256 == 0:
        if pending is None:
            fnk = base.kernel("q2_pf_hc_norm_normed_none", _HC_NORM_NORMED_NONE_256,
                              ["H", "NW", "eps"], ["HN", "NORMED"])
            h_new, normed = fnk(inputs=[h, hc.scale, eps], template=[("S", streams), ("D", dims)],
                                grid=(streams * 256, rows, 1), threadgroup=(256, 1, 1),
                                output_shapes=[(rows, wide), (rows, wide)],
                                output_dtypes=[mx.bfloat16, mx.bfloat16])
        else:
            fnk = base.kernel("q2_pf_hc_norm_normed_plain", _HC_NORM_NORMED_PLAIN_256,
                              ["H", "INJ", "BR", "NW", "eps"], ["HN", "NORMED"])
            h_new, normed = fnk(inputs=[h, pending[1], pending[0], hc.scale, eps], template=[("S", streams), ("D", dims)],
                                grid=(streams * 256, rows, 1), threadgroup=(256, 1, 1),
                                output_shapes=[(rows, wide), (rows, wide)],
                                output_dtypes=[mx.bfloat16, mx.bfloat16])
    else:
        if pending is None:
            h_new, ssp = hc_norm(h, streams=streams)
        else:
            h_new, ssp = hc_norm(h, streams=streams, write_back="plain", branch=(pending[0],), inject=pending[1])
        normed_k = base.kernel("tf_hc_normed_vec", _HC_NORMED, ["HN", "SSP", "NW", "eps"], ["NORMED"], header=_HEADER)
        normed = normed_k(inputs=[h_new, ssp, hc.scale, eps], template=[("S", streams), ("D", dims)],
                          grid=(wide // 8, rows, 1), threadgroup=(min(wide // 8, 256), 1, 1), output_shapes=[(rows, wide)],
                          output_dtypes=[mx.bfloat16])[0]
    dn = _qmm(normed, hc.down)                                          # [R, LOW (+ S inject rows)]
    nd = int(dn.shape[1])
    low = hc.low
    act_k = base.kernel("tf_hc_act", _HC_ACT, ["DN"], ["ACT", "INJ"], header=_HEADER)
    act, inj = act_k(inputs=[dn], template=[("S", streams), ("LOW", low), ("ND", nd)],
                     grid=(nd, rows, 1), threadgroup=(min(nd, 256), 1, 1),
                     output_shapes=[(rows, low), (rows, streams)], output_dtypes=[mx.bfloat16, mx.bfloat16])
    up = _qmm(act, hc.up)                                               # [R, S*D]
    mix_k = base.kernel("tf_hc_mix_vec", _HC_MIX, ["UP", "NORMED"], ["MIXED"], header=_HEADER)
    mixed = mix_k(inputs=[up, normed], template=[("S", streams), ("D", dims)],
                  grid=(dims // 8, rows, 1), threadgroup=(min(dims // 8, 256), 1, 1), output_shapes=[(rows, dims)],
                  output_dtypes=[mx.bfloat16])[0]
    return h_new, mixed, (inj if nd > low else None)


QUEUE_LAYERS = 1                    # R19: 1 layer in flight saves 3.1 GiB peak mem on 48GB Mac Studio + faster warm 4K!


def hidden(model: Any, tokens: np.ndarray, cache: list[Any]) -> mx.array:
    """Qwen4Exp.hidden for a prompt chunk (batch 1); the same graph and bits however it is sliced."""

    fused = model.__dict__["fused"]
    streams = model.args.hc_count
    eps = fused.eps
    h = model.model.embed_tokens(mx.array(tokens.astype(np.int32)))[0]
    h = mx.tile(h, (1, streams))                                        # [L, S*D]
    pending = None
    queued = None
    depth = model.__dict__.get("prefill_queue", QUEUE_LAYERS)          # 1 where memory is tight
    states: list[mx.array] = []
    for i, (layer, c) in enumerate(zip(model.layers, cache)):
        entry = fused.layers[i]
        if "ple" in layer:
            if pending is not None:
                h = hc_norm(h, streams=streams, write_back="plain", branch=(pending[0],), inject=pending[1])[0]
                pending = None
            h = h + layer.ple(h[None], tokens, c)[0]
        h, mixed, inj = hyper_connection(entry["attn_hc"], h, pending, streams=streams, eps=eps)
        mixer = layer.linear_attn if layer.is_linear else layer.self_attn
        branch = mixer(mixed[None], c)[0]
        h, mixed, inj2 = hyper_connection(entry["mlp_hc"], h, (branch, inj), streams=streams, eps=eps)
        pending = (layer.mlp(mixed[None])[0], inj2)
        states += c.state                   # evaluated with its layer, so the chunk's inputs they read go with it
        if depth and (i + 1) % depth == 0:
            step = (h, *pending, *states)
            states = []
            if _Q2_HC_OPT and queued is not None:
                mx.eval(*queued)
            mx.async_eval(*step)
            if not _Q2_HC_OPT and queued is not None:
                mx.eval(*queued)
            queued = step
    if _Q2_HC_OPT and queued is not None:
        mx.eval(*queued)
    h, mixed, _ = hyper_connection(fused.mixer, h, pending, streams=streams, eps=eps)
    model.__dict__["last_streams"] = h                                  # [L, S*D]: the streams before the mixer
    return mixed[None]


def hidden_pass(model: Any, tokens: np.ndarray, cache: list[Any], sizes: Any) -> mx.array:
    """``hidden`` for consecutive prompt chunks in one forward, each with its own forward's bits."""

    from tensorfold.kernels.qwen.flash_next.v1 import prefill_mm

    sizes = tuple(int(n) for n in sizes)
    if len(sizes) == 1:
        return hidden(model, tokens, cache)
    if sum(sizes) != int(tokens.shape[1]) or tokens.shape[0] != 1:
        raise ValueError(f"hidden_pass: chunks of {sizes} rows for {tokens.shape} tokens")
    if any("streamer" in layer.mlp.__dict__ for layer in model.layers):
        raise ValueError("hidden_pass: experts streamed from SSD take each chunk alone")
    fused = model.__dict__["fused"]
    streams = model.args.hc_count
    eps = fused.eps
    starts = [sum(sizes[:j]) for j in range(len(sizes))]
    h = model.model.embed_tokens(mx.array(tokens.astype(np.int32)))[0]
    h = mx.tile(h, (1, streams))                                        # [L, S*D]
    pending = None
    queued = None
    depth = model.__dict__.get("prefill_queue", QUEUE_LAYERS)
    states: list[mx.array] = []
    with prefill_mm.prompt_pass(sizes):
        for i, (layer, c) in enumerate(zip(model.layers, cache)):
            entry = fused.layers[i]
            if "ple" in layer:
                if pending is not None:
                    h = hc_norm(h, streams=streams, write_back="plain", branch=(pending[0],), inject=pending[1])[0]
                    pending = None
                h = h + mx.concatenate([layer.ple(h[a:a + n][None], tokens[:, a:a + n], c)[0]
                                        for a, n in zip(starts, sizes)])
            h, mixed, inj = hyper_connection(entry["attn_hc"], h, pending, streams=streams, eps=eps)
            mixer = layer.linear_attn if layer.is_linear else layer.self_attn
            branch = mx.concatenate([mixer(mixed[a:a + n][None], c)[0] for a, n in zip(starts, sizes)])
            h, mixed, inj2 = hyper_connection(entry["mlp_hc"], h, (branch, inj), streams=streams, eps=eps)
            if prefill_mm.moe_applies(layer.mlp, mixed[None]):
                routed = layer.mlp(mixed[None])[0]                      # routed chunk by chunk, experts at once
            else:                                                       # other expert formats: each chunk alone
                routed = mx.concatenate([layer.mlp(mixed[a:a + n][None])[0] for a, n in zip(starts, sizes)])
            pending = (routed, inj2)
            states += c.state
            if depth and (i + 1) % depth == 0:
                step = (h, *pending, *states)
                states = []
                if _Q2_HC_OPT and queued is not None:
                    mx.eval(*queued)
                mx.async_eval(*step)
                if not _Q2_HC_OPT and queued is not None:
                    mx.eval(*queued)
                queued = step
        if _Q2_HC_OPT and queued is not None:
            mx.eval(*queued)
        h, mixed, _ = hyper_connection(fused.mixer, h, pending, streams=streams, eps=eps)
    model.__dict__["last_streams"] = h                                  # [L, S*D]: the streams before the mixer
    return mixed[None]
