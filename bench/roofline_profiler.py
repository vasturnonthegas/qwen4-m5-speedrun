#!/usr/bin/env python3
"""Per-stage Metal 4 roofline profiler & active-bytes audit for Qwen4-35B-A3B on Apple M5 Max.

Provides:
  1. Pure-CPU safetensors checkpoint byte audit & analytical active-bytes model per stage.
  2. Live Metal 4 DRAM (512 MiB) & SLC (16 MiB) bandwidth calibration on macOS 26.6.2.
  3. Isolated per-stage timing across W in {1, 2, 4, 6, 8, 16} for Mode B (top_k=7) and Mode C (top_k=6),
     including empirical unique routed expert counts U(W, k) and short (128) vs long (4096) context QSA.
  4. Full 40-layer FusedDecode forward timing & Python dispatch overhead measurement.
  5. Live speculative round profiling on SPEED_WORKLOADS (both unperturbed throughput and phase-synced breakdown).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
ENGINE_DIR = REPO_ROOT / "engine"
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from eval_suite import SPEED_WORKLOADS  # noqa: E402

REF_DRAM_GBS = 506.5
DEFAULT_MODEL_DIR = Path(
    "/Users/taj/.cache/huggingface/hub/"
    "models--vkhrystych--Qwen4-35B-A3B-M5-Speedrun/"
    "snapshots/ba5acde144264957250c071c111432b37c4c3bde"
)


# ---------------------------------------------------------------------------
# 1. Pure-CPU Checkpoint Byte Audit & Analytical Active-Bytes Roofline Model
# ---------------------------------------------------------------------------
def _classify_tensor(name: str) -> str:
    if ".mtp." in name or name.startswith("language_model.mtp"):
        return "mtp"
    if ".ple_embedding." in name:
        return "ple_table"
    if ".ple." in name:
        return "ple_proj"
    if ".switch_mlp." in name:
        return "moe_routed"
    if ".shared_expert" in name or ".mlp.gate." in name:
        return "moe_shared_router"
    if ".linear_attn." in name:
        return "gdn"
    if ".self_attn." in name:
        return "qsa"
    if "hyper_connection" in name:
        return "hc"
    if "lm_head" in name:
        return "lm_head"
    if "embed_tokens" in name:
        return "embed_tokens"
    return "other"


def inspect_checkpoint_tensors(model_dir: Path) -> dict[str, Any]:
    """Read safetensors headers on CPU (zero weight loading) to obtain exact per-subsystem byte totals."""
    model_dir = Path(model_dir)
    cfg = json.loads((model_dir / "config.json").read_text())
    by_group: dict[str, int] = {}
    tensor_counts: dict[str, int] = {}
    total_bytes = 0
    per_expert_bytes = 0

    for sf in sorted(model_dir.glob("model-*.safetensors")):
        with open(sf, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            nb = int(v["data_offsets"][1]) - int(v["data_offsets"][0])
            grp = _classify_tensor(k)
            by_group[grp] = by_group.get(grp, 0) + nb
            tensor_counts[grp] = tensor_counts.get(grp, 0) + 1
            total_bytes += nb
            if k.startswith("language_model.model.layers.0.mlp.switch_mlp."):
                per_expert_bytes += nb

    num_layers = int(cfg.get("num_hidden_layers", 40))
    num_experts = int(cfg.get("num_experts", 256))
    # Layer 0 has all 256 experts stacked along axis 0
    single_expert_bytes = per_expert_bytes // num_experts if per_expert_bytes else 1_966_080

    # Derive exact MTP dense vs routed expert bytes from mtp total
    mtp_total = by_group.get("mtp", 0)
    mtp_routed = single_expert_bytes * num_experts
    mtp_dense = max(0, mtp_total - mtp_routed)

    return {
        "model_dir": str(model_dir),
        "total_bytes": total_bytes,
        "total_gb": round(total_bytes / 1e9, 3),
        "total_gib": round(total_bytes / (1024**3), 3),
        "num_layers": num_layers,
        "num_gdn_layers": sum(1 for t in cfg.get("layer_types", []) if t == "linear_attention"),
        "num_qsa_layers": sum(1 for t in cfg.get("layer_types", []) if t != "linear_attention"),
        "num_experts": num_experts,
        "base_top_k": int(cfg.get("num_experts_per_tok", 8)),
        "single_expert_bytes": single_expert_bytes,
        "by_group_bytes": by_group,
        "by_group_mb": {k: round(v / 1e6, 3) for k, v in sorted(by_group.items(), key=lambda kv: -kv[1])},
        "tensor_counts": tensor_counts,
        "mtp_dense_bytes": mtp_dense,
        "mtp_routed_bytes": mtp_routed,
    }


def expected_unique_experts(num_experts: int, top_k: int, rows: int) -> float:
    """Analytical coupon-collector lower bound (uniform random experts): E[unique] = N * (1 - (1 - k/N)^R)."""
    if rows <= 1:
        return float(top_k)
    return float(num_experts) * (1.0 - (1.0 - float(top_k) / float(num_experts)) ** float(rows))


def stage_active_bytes(
    ckpt: dict[str, Any],
    *,
    top_k: int = 7,
    rows: int = 1,
    context_len: int = 128,
    unique_experts: float | None = None,
    gdn_write_state: bool = True,
    lmhead_mode: str = "m2_2b_rerank",
    draft_vocab: int = 79616,
    mtp_topk: int = 8,
    mtp_unique_experts: float | None = None,
) -> dict[str, float]:
    """Compute exact active DRAM bytes per forward for every Qwen4-35B-A3B subsystem."""
    by_g = ckpt["by_group_bytes"]
    n_layers = ckpt["num_layers"]
    n_gdn = ckpt["num_gdn_layers"]
    n_qsa = ckpt["num_qsa_layers"]
    n_exp = ckpt["num_experts"]
    se_bytes = ckpt["single_expert_bytes"]

    # 1. Token embedding: W rows * 2048 * 0.625 bytes (4b g32 payload + scale/bias) + bf16 write (4*2048*2 per row)
    embed_bytes = rows * (2048 * 0.625 + 4 * 2048 * 2)

    # 2. PLE (Layer 2): 13.27 MB dense projections + 16 * 64 B random cache-line fetches per row
    ple_bytes = float(by_g["ple_proj"]) + rows * 16.0 * 64.0

    # 3. 81x HyperConnections: 216.63 MB weights + ~3x [R, 8192] bf16 stream RW per HC call
    hc_bytes = float(by_g["hc"]) + 81.0 * (rows * 8192.0 * 2.0 * 3.0)

    # 4. 30x GDN: 633.58 MB weights + 30 * 32 * 128 * 128 * 2 B (31.46 MB) FP16 SSM state read (+ write if write_mode != 0)
    gdn_ssm_state = float(n_gdn) * 32.0 * 128.0 * 128.0 * 2.0
    gdn_conv_state = float(n_gdn) * 3.0 * 8192.0 * 2.0 * 2.0
    gdn_bytes = float(by_g["gdn"]) + gdn_ssm_state * (2.0 if gdn_write_state else 1.0) + gdn_conv_state

    # 5. 10x Sparse Attention + Indexer: 178.62 MB weights + KV/indexer cache traffic
    #    Each position in each QSA layer holds 2 KV heads * 256 dims * 2 (K+V) * 2 (bf16) = 2048 B
    #    Past 2048 tokens, indexer selects 512 blocks * 4 = 2048 keys + tail, plus pooled block scoring (nb * 128 * 2 B)
    attended_keys = min(context_len, 2048)
    kv_read_bytes = float(n_qsa) * attended_keys * 2.0 * 256.0 * 2.0 * 2.0
    pooled_read_bytes = (
        float(n_qsa) * (context_len // 4) * 128.0 * 2.0 if context_len > 2048 else 0.0
    )
    kv_write_bytes = float(n_qsa) * rows * (2048.0 + 256.0)
    qsa_bytes = float(by_g["qsa"]) + kv_read_bytes + pooled_read_bytes + kv_write_bytes

    # 6. 40x MoE: shared expert + bf16 router (120.75 MB) + U(W, k) unique routed experts per layer
    u_exp = float(top_k) if rows <= 1 else (
        float(unique_experts) if unique_experts is not None else expected_unique_experts(n_exp, top_k, rows)
    )
    moe_bytes = float(by_g["moe_shared_router"]) + float(n_layers) * u_exp * float(se_bytes)

    # 7. LM Head: R15 m2_2b_rerank = 248320*2048*0.25 + 248320*2 (127.64 MB) + 96*2048*0.625 (0.12 MB)
    if lmhead_mode == "m2_2b_rerank":
        lmhead_bytes = 248320.0 * 2048.0 * 0.25 + 248320.0 * 2.0 + rows * 96.0 * 2048.0 * 0.625
    else:
        lmhead_bytes = float(by_g["lm_head"])

    # 8. MTP Draft: blk.40 dense (34.17 MB) + U_mtp * 1.97 MB + draft_head (draft_vocab * 2048 * 0.625)
    u_mtp = float(mtp_topk) if rows <= 1 else (
        float(mtp_unique_experts) if mtp_unique_experts is not None else expected_unique_experts(n_exp, mtp_topk, rows)
    )
    mtp_backbone_bytes = float(ckpt["mtp_dense_bytes"]) + u_mtp * float(se_bytes)
    draft_head_bytes = float(draft_vocab) * 2048.0 * 0.625
    mtp_step_bytes = mtp_backbone_bytes + draft_head_bytes

    backbone_total = embed_bytes + ple_bytes + hc_bytes + gdn_bytes + qsa_bytes + moe_bytes
    return {
        "embed": embed_bytes,
        "ple": ple_bytes,
        "hc_81x": hc_bytes,
        "gdn_30x": gdn_bytes,
        "qsa_10x": qsa_bytes,
        "moe_40x": moe_bytes,
        "backbone_total": backbone_total,
        "lm_head": lmhead_bytes,
        "mtp_backbone": mtp_backbone_bytes,
        "mtp_draft_head": draft_head_bytes,
        "mtp_1step_total": mtp_step_bytes,
        "unique_experts_assumed": u_exp,
    }


def compute_roofline_metrics(
    stage_name: str,
    active_bytes: float,
    measured_ms: float,
    *,
    ref_dram_gbs: float = REF_DRAM_GBS,
    live_dram_gbs: float | None = None,
) -> dict[str, Any]:
    """Compute theoretical DRAM floor, achieved GB/s, efficiency %, and excess ms for one stage."""
    active_mb = active_bytes / 1e6
    roof_506_ms = (active_bytes / (ref_dram_gbs * 1e9)) * 1e3
    achieved_gbs = (active_bytes / 1e9) / (measured_ms / 1e3) if measured_ms > 0 else 0.0
    util_506_pct = (100.0 * roof_506_ms / measured_ms) if measured_ms > 0 else 0.0
    excess_506_ms = measured_ms - roof_506_ms

    out: dict[str, Any] = {
        "stage": stage_name,
        "active_bytes": int(round(active_bytes)),
        "active_mb": round(active_mb, 2),
        "measured_ms": round(measured_ms, 3),
        "roofline_506_ms": round(roof_506_ms, 3),
        "achieved_gb_s": round(achieved_gbs, 2),
        "util_506_pct": round(util_506_pct, 1),
        "excess_506_ms": round(excess_506_ms, 3),
    }
    if live_dram_gbs and live_dram_gbs > 0:
        roof_live_ms = (active_bytes / (live_dram_gbs * 1e9)) * 1e3
        out["roofline_live_ms"] = round(roof_live_ms, 3)
        out["util_live_pct"] = round((100.0 * roof_live_ms / measured_ms) if measured_ms > 0 else 0.0, 1)
        out["excess_live_ms"] = round(measured_ms - roof_live_ms, 3)
    return out


def rank_bottlenecks(stages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort stages descending by excess_506_ms (headroom above theoretical DRAM floor) with percentage shares."""
    total_ms = sum(max(0.0, float(s.get("measured_ms", 0.0))) for s in stages) or 1e-9
    total_excess = sum(max(0.0, float(s.get("excess_506_ms", 0.0))) for s in stages) or 1e-9
    ranked = sorted(stages, key=lambda s: float(s.get("excess_506_ms", 0.0)), reverse=True)
    out = []
    for idx, s in enumerate(ranked, 1):
        ms = float(s.get("measured_ms", 0.0))
        ex = float(s.get("excess_506_ms", 0.0))
        out.append({
            **s,
            "rank": idx,
            "pct_of_total_ms": round(100.0 * ms / total_ms, 1),
            "pct_of_excess_ms": round(100.0 * max(0.0, ex) / total_excess, 1),
        })
    return out


# ---------------------------------------------------------------------------
# 2. Live Metal 4 DRAM & SLC Bandwidth Calibration Microbenchmark
# ---------------------------------------------------------------------------
_BW_READ_SRC = r"""
  const uint tid = thread_position_in_threadgroup.x;
  const uint tgid = threadgroup_position_in_grid.x;
  const uint ntgs = threadgroups_per_grid.x;
  const uint nvec = dims[0];
  const uint reps = dims[1];
  const uint mask = dims[2];
  const device uint4* src = (const device uint4*)BUF;
  uint4 acc = uint4(0u);
  for (uint r = 0; r < reps; r++) {
    const uint shift = r * 4096u;
    for (uint i = tgid * 256u + tid; i < nvec; i += ntgs * 256u) {
      acc ^= src[(i + shift) & mask];
    }
  }
  const uint s = acc.x ^ acc.y ^ acc.z ^ acc.w;
  const uint rsum = simd_sum(s);
  if (thread_index_in_simdgroup == 0 && simdgroup_index_in_threadgroup == 0) {
    OUT[tgid] = rsum;
  }
"""

_BW_COPY_SRC = r"""
  const uint tid = thread_position_in_threadgroup.x;
  const uint tgid = threadgroup_position_in_grid.x;
  const uint ntgs = threadgroups_per_grid.x;
  const uint nvec = dims[0];
  const device uint4* src = (const device uint4*)SRC;
  device uint4* dst = (device uint4*)DST;
  for (uint i = tgid * 256u + tid; i < nvec; i += ntgs * 256u) {
    dst[i] = src[i];
  }
"""


def measure_memory_roofline() -> dict[str, Any]:
    """Measure live Metal 4 sustained DRAM (512 MiB) & SLC (16 MiB) bandwidth on M5 Max."""
    import mlx.core as mx

    k_read = mx.fast.metal_kernel(
        name="q1_bw_read_u4_v2", input_names=["BUF", "dims"], output_names=["OUT"], source=_BW_READ_SRC
    )
    k_copy = mx.fast.metal_kernel(
        name="q1_bw_copy_u4_v2", input_names=["SRC", "dims"], output_names=["DST"], source=_BW_COPY_SRC
    )

    def bench_read(size_mb: int, reps: int, ntgs: int = 320, warmup: int = 5, iters: int = 16) -> dict[str, float]:
        nbytes = size_mb * 1024 * 1024
        n_u32 = nbytes // 4
        nvec = nbytes // 16
        mask = nvec - 1
        assert (nvec & mask) == 0, "size_mb must be a power of 2 MiB"
        buf = mx.arange(n_u32, dtype=mx.uint32)
        dims = mx.array([nvec, reps, mask], dtype=mx.uint32)
        mx.eval(buf, dims)
        mx.synchronize()
        for _ in range(warmup):
            out = k_read(
                inputs=[buf, dims], grid=(ntgs * 256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(ntgs,)], output_dtypes=[mx.uint32],
            )[0]
            mx.eval(out)
        mx.synchronize()
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            out = k_read(
                inputs=[buf, dims], grid=(ntgs * 256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(ntgs,)], output_dtypes=[mx.uint32],
            )[0]
            mx.eval(out)
            mx.synchronize()
            times.append(time.perf_counter() - t0)
        del buf
        mx.clear_cache()
        med_s = statistics.median(times)
        min_s = min(times)
        total_bytes = float(nbytes) * float(reps)
        return {
            "size_mib": size_mb,
            "reps": reps,
            "total_gib_read": round(total_bytes / (1024**3), 3),
            "median_ms": round(med_s * 1e3, 3),
            "min_ms": round(min_s * 1e3, 3),
            "median_gb_s": round((total_bytes / 1e9) / med_s, 2),
            "peak_gb_s": round((total_bytes / 1e9) / min_s, 2),
        }

    def bench_copy(size_mb: int, ntgs: int = 320, warmup: int = 5, iters: int = 16) -> dict[str, float]:
        nbytes = size_mb * 1024 * 1024
        n_u32 = nbytes // 4
        nvec = nbytes // 16
        src = mx.ones((n_u32,), dtype=mx.uint32)
        dims = mx.array([nvec], dtype=mx.uint32)
        mx.eval(src, dims)
        mx.synchronize()
        for _ in range(warmup):
            dst = k_copy(
                inputs=[src, dims], grid=(ntgs * 256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(n_u32,)], output_dtypes=[mx.uint32],
            )[0]
            mx.eval(dst)
        mx.synchronize()
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            dst = k_copy(
                inputs=[src, dims], grid=(ntgs * 256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(n_u32,)], output_dtypes=[mx.uint32],
            )[0]
            mx.eval(dst)
            mx.synchronize()
            times.append(time.perf_counter() - t0)
        del src
        mx.clear_cache()
        med_s = statistics.median(times)
        min_s = min(times)
        total_rw_gb = (2.0 * nbytes) / 1e9
        return {
            "size_mib_each": size_mb,
            "median_ms": round(med_s * 1e3, 3),
            "median_gb_s": round(total_rw_gb / med_s, 2),
            "peak_gb_s": round(total_rw_gb / min_s, 2),
        }

    dram_read_512 = bench_read(512, reps=4, ntgs=320, warmup=4, iters=16)
    dram_copy_256 = bench_copy(256, ntgs=320, warmup=4, iters=16)
    slc_read_16 = bench_read(16, reps=128, ntgs=320, warmup=6, iters=20)
    slc_read_32 = bench_read(32, reps=64, ntgs=320, warmup=6, iters=20)
    return {
        "ref_dram_gb_s": REF_DRAM_GBS,
        "dram_read_512mib": dram_read_512,
        "dram_copy_256mib": dram_copy_256,
        "slc_read_16mib": slc_read_16,
        "slc_read_32mib": slc_read_32,
        "measured_dram_gb_s": dram_read_512["median_gb_s"],
        "measured_slc_tb_s": round(slc_read_16["median_gb_s"] / 1000.0, 3),
    }


# ---------------------------------------------------------------------------
# 3. Hardware Metadata & Live Model Profiling
# ---------------------------------------------------------------------------
def _hardware_manifest() -> dict[str, Any]:
    import mlx.core as mx

    def sysctl(key: str) -> str:
        try:
            return subprocess.check_output(["sysctl", "-n", key], text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return ""

    info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
    sw_ver = subprocess.check_output(["sw_vers", "-productVersion"], text=True).strip()
    sw_bld = subprocess.check_output(["sw_vers", "-buildVersion"], text=True).strip()
    return {
        "hw_model": sysctl("hw.model"),
        "cpu_brand": sysctl("machdep.cpu.brand_string"),
        "memsize_bytes": int(sysctl("hw.memsize") or 0),
        "ncpu": int(sysctl("hw.ncpu") or 0),
        "os": f"macOS {sw_ver} ({sw_bld})",
        "mlx_version": mx.__version__,
        "metal_device": info.get("device_name"),
        "metal_architecture": info.get("architecture"),
        "max_recommended_working_set_gib": round(
            int(info.get("max_recommended_working_set_size", 0) or 0) / (1024**3), 3
        ),
        "max_buffer_length_gib": round(int(info.get("max_buffer_length", 0) or 0) / (1024**3), 3),
    }


def _bench_ms(fn, warmup: int = 3, iters: int = 10) -> dict[str, float]:
    import mlx.core as mx

    for _ in range(warmup):
        res = fn()
        if isinstance(res, (tuple, list)):
            mx.eval(*res)
        elif res is not None:
            mx.eval(res)
    mx.synchronize()
    times_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        res = fn()
        if isinstance(res, (tuple, list)):
            mx.eval(*res)
        elif res is not None:
            mx.eval(res)
        mx.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1e3)
    return {
        "median_ms": round(statistics.median(times_ms), 3),
        "min_ms": round(min(times_ms), 3),
        "mean_ms": round(statistics.mean(times_ms), 3),
        "stdev_ms": round(statistics.stdev(times_ms), 3) if len(times_ms) > 1 else 0.0,
    }


def _configure_serve_env() -> None:
    """Apply exact Mode B/C serve.sh environment defaults before MLX / TensorFold model load."""
    os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "200")
    os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "100000")
    os.environ.setdefault("TF_FLASH_MTP", "5")
    os.environ.setdefault("TF_MTP_DEPTH_MODE", "stock")
    os.environ.setdefault("TF_MTP_PRIOR", "0.86,0.80,0.73,0.70,0.68,0.65,0.60")
    os.environ.setdefault("TF_MTP_TOPK", "8")
    os.environ.setdefault("TF_NGRAM_HOST", "0")
    os.environ.setdefault("TF_WIRE_LIMIT_GB", "22.0")
    os.environ.setdefault("TENSORFOLD_MEMORY_LIMIT_GB", "37.4")


def _capture_real_activations(runtime: Any, tok: Any) -> dict[str, Any]:
    """Capture realistic decoder hidden activations (16 rows) by prefilling + decoding a code prompt."""
    import mlx.core as mx
    import numpy as np

    fused = runtime.fused
    model = runtime.model
    prompt_text = SPEED_WORKLOADS[0]["prompt"]
    prompt_ids = tok.encode(prompt_text, add_special_tokens=False)
    cache = runtime.make_cache()
    # Prefill prompt in one pass, then decode 16 real tokens capturing per-layer MoE inputs
    _ = runtime.hidden(np.array([prompt_ids], dtype=np.int64), cache[: runtime.layer_count])
    mx.eval(*[s for c in cache[: runtime.layer_count] for s in c.state])

    # Collect 16 real hidden states per layer by stepping 16 tokens one by one
    # First get first token
    hidden = runtime.hidden(np.array([[prompt_ids[-1]]], dtype=np.int64), cache[: runtime.layer_count])
    tok_id = int(runtime.head_greedy_exact(hidden)[0].item())
    # Re-create fresh cache and decode 16 tokens collecting mixed inputs at each MoE layer
    # Actually simpler: run 16 single-token steps and capture layer inputs on the 40 layers
    moe_inputs: list[list[mx.array]] = [[] for _ in model.layers]
    gdn_sample_x: list[mx.array] = []
    qsa_sample_x: list[mx.array] = []
    stream_sample_h: list[mx.array] = []
    hc_sample_inj: list[mx.array] = []

    from tensorfold.kernels.qwen.flash_next.v1 import embed as k_embed

    for step_idx in range(16):
        tokens_arr = np.array([[tok_id]], dtype=np.int64)
        h = k_embed.embed_rows(tokens_arr.reshape(-1), model.model.embed_tokens, tile=fused.streams)
        pending = ("none", (), None)
        for i, layer in enumerate(model.layers):
            c = cache[i]
            if "ple" in layer:
                h = fused._write_back(h, pending)
                pending = ("none", (), None)
                h = fused._ple(layer.ple, h, tokens_arr, c)
            entry = fused.layers[i]
            if i == 0:
                stream_sample_h.append(h)
            h, mixed, inj = fused._hc(h, pending, entry["attn_hc"])
            if layer.is_linear:
                if i == 0:
                    gdn_sample_x.append(mixed)
                out = fused._gdn(i, mixed, c)
            else:
                if i == 3:
                    qsa_sample_x.append(mixed)
                out = fused._attention(i, mixed, c)
            h, mixed_mlp, inj2 = fused._hc(h, ("plain", (out,), inj), entry["mlp_hc"])
            if i == 0:
                hc_sample_inj.append(inj2)
            moe_inputs[i].append(mixed_mlp)
            h, pending = fused._moe(i, mixed_mlp, h, inj2)
        h, mixed_final, _ = fused._hc(h, pending, fused.mixer)
        nxt = runtime.head_greedy_exact(mixed_final[None])
        mx.eval(nxt)
        tok_id = int(nxt[0].item())

    layer_moe_16 = [mx.concatenate(xs, axis=0) for xs in moe_inputs]
    h_16 = mx.concatenate(stream_sample_h, axis=0)
    gdn_x_16 = mx.concatenate(gdn_sample_x, axis=0)
    qsa_x_16 = mx.concatenate(qsa_sample_x, axis=0)
    inj_16 = mx.concatenate(hc_sample_inj, axis=0)
    mx.eval(*layer_moe_16, h_16, gdn_x_16, qsa_x_16, inj_16, mixed_final)
    return {
        "moe_x_16": layer_moe_16,
        "h_16": h_16,
        "gdn_x_16": gdn_x_16,
        "qsa_x_16": qsa_x_16,
        "inj_16": inj_16,
    }


def measure_unique_experts(runtime: Any, moe_x_16: list[mx.array], widths: list[int], top_ks: list[int]) -> dict[str, Any]:
    """Measure empirical mean unique routed experts per layer across real decoder activations."""
    import mlx.core as mx
    import numpy as np
    from tensorfold.kernels.qwen.flash_next.v1 import experts as k_exp

    fused = runtime.fused
    out: dict[str, Any] = {}
    for k in top_ks:
        k_res: dict[str, Any] = {}
        for w in widths:
            layer_uniques = []
            for idx, entry in enumerate(fused.layers):
                moe, router_rows = entry["moe"]
                x = moe_x_16[idx][:w]
                logits = k_exp.router(x, router_rows, split=True)
                probs = mx.softmax(logits[:, :256], axis=-1)
                top_ids = mx.argpartition(probs, kth=-k, axis=-1)[..., -k:]
                mx.eval(top_ids)
                arr = np.asarray(top_ids, dtype=np.int32).reshape(-1)
                layer_uniques.append(int(np.unique(arr).size))
            mean_u = float(statistics.mean(layer_uniques))
            k_res[str(w)] = {
                "empirical_unique_mean": round(mean_u, 2),
                "analytical_uniform": round(expected_unique_experts(256, k, w), 2),
                "min_layer": min(layer_uniques),
                "max_layer": max(layer_uniques),
                "coalescing_reuse_pct": round(100.0 * (1.0 - mean_u / (w * k)), 1),
            }
        out[f"k{k}"] = k_res
    return out


def profile_isolated_stages(
    runtime: Any,
    acts: dict[str, Any],
    ckpt: dict[str, Any],
    *,
    dram_live_gbs: float,
    widths: tuple[int, ...] = (1, 2, 4, 6, 8, 16),
) -> dict[str, Any]:
    """Benchmark every Qwen4-35B-A3B stage across speculative widths and context lengths."""
    import mlx.core as mx
    import numpy as np
    from tensorfold.families.qwen4_exp.decode import first, project
    from tensorfold.families.qwen4_exp.model import AttentionCache, LinearCache
    from tensorfold.families.qwen4_exp.mtp_cache import MTPCache
    from tensorfold.kernels.qwen.flash_next.v1 import attention as k_attn
    from tensorfold.kernels.qwen.flash_next.v1 import embed as k_embed
    from tensorfold.kernels.qwen.flash_next.v1 import experts as k_exp
    from tensorfold.kernels.qwen.flash_next.v1 import gdn as k_gdn
    from tensorfold.kernels.qwen.flash_next.v1 import hc as k_hc

    fused = runtime.fused
    model = runtime.model
    cfg = runtime.args

    gdn_indices = [i for i, l in enumerate(model.layers) if l.is_linear]
    qsa_indices = [i for i, l in enumerate(model.layers) if not l.is_linear]
    ple_idx = next(i for i, l in enumerate(model.layers) if "ple" in l)
    ple_layer = model.layers[ple_idx].ple

    # Measure empirical unique experts once
    emp_u = measure_unique_experts(runtime, acts["moe_x_16"], list(widths), [6, 7, 8])

    # Pre-populate realistic caches for GDN (30 layers) and QSA (short=128 & long=4096)
    gdn_caches = []
    for _ in gdn_indices:
        c = LinearCache()
        c.conv = mx.zeros((1, cfg.linear_conv_kernel_dim - 1, 2 * 16 * 128 + 32 * 128), dtype=mx.bfloat16)
        c.ssm = mx.zeros((1, cfg.linear_num_value_heads, cfg.linear_value_head_dim, cfg.linear_key_head_dim), dtype=mx.float16)
        mx.eval(c.conv, c.ssm)
        gdn_caches.append(c)

    def make_qsa_caches(ctx_len: int) -> list[AttentionCache]:
        out_c = []
        cap = ((ctx_len + 32 + 255) // 256) * 256
        for _ in qsa_indices:
            c = AttentionCache()
            c.keys = mx.zeros((1, cfg.num_key_value_heads, cap, cfg.head_dim), dtype=mx.bfloat16)
            c.values = mx.zeros((1, cfg.num_key_value_heads, cap, cfg.head_dim), dtype=mx.bfloat16)
            c.index_keys = mx.zeros((1, cap, cfg.indexer_head_dim), dtype=mx.bfloat16)
            blocks = (ctx_len + 32) // cfg.indexer_compress_ratio
            if blocks > 0:
                p_cap = ((blocks + 255) // 256) * 256
                buf = mx.random.normal((1, p_cap, cfg.indexer_head_dim)).astype(mx.bfloat16)
                c._pooled_buf = buf
                c.pooled = buf[:, :blocks]
            c.offset = ctx_len
            mx.eval(*[a for a in (c.keys, c.values, c.index_keys, c._pooled_buf) if a is not None])
            out_c.append(c)
        return out_c

    qsa_caches_128 = make_qsa_caches(128)
    qsa_caches_4096 = make_qsa_caches(4096)

    # Pre-build sample GDN/QSA/MoE intermediates for sub-stage timing
    moe_logits_16 = []
    for idx, entry in enumerate(fused.layers):
        _, rr = entry["moe"]
        lg = k_exp.router(acts["moe_x_16"][idx], rr, split=True)
        mx.eval(lg)
        moe_logits_16.append(lg)

    # Mock plain & grouped branches for realistic 81x HC timing
    plain_branch_16 = acts["gdn_x_16"]
    sw0 = model.layers[0].mlp.switch_mlp
    se0 = model.layers[0].mlp.shared_expert
    _, dummy_grouped_k7 = k_exp.moe_forward(
        acts["moe_x_16"][0], moe_logits_16[0], 7, 256,
        sw0.gate_proj, sw0.up_proj, sw0.down_proj,
        (se0.gate_proj, se0.up_proj, se0.down_proj), norm_top_k=8,
    )
    mx.eval(*dummy_grouped_k7)

    # MTP cache at ctx=128
    mtp_cache = MTPCache()
    mtp_cache.keys = mx.zeros((1, cfg.num_key_value_heads, 256, cfg.head_dim), dtype=mx.bfloat16)
    mtp_cache.values = mx.zeros((1, cfg.num_key_value_heads, 256, cfg.head_dim), dtype=mx.bfloat16)
    mtp_cache.index_keys = mx.zeros((1, 256, cfg.indexer_head_dim), dtype=mx.bfloat16)
    mtp_cache.offset = 128
    mx.eval(mtp_cache.keys, mtp_cache.values, mtp_cache.index_keys)

    window_table: dict[str, Any] = {}
    for w in widths:
        print(f"[roofline] Profiling isolated stages at W={w}...", flush=True)
        h_w = acts["h_16"][:w]
        gx_w = acts["gdn_x_16"][:w]
        qx_w = acts["qsa_x_16"][:w]
        inj_w = acts["inj_16"][:w]
        pb_w = plain_branch_16[:w]
        gb_w = (dummy_grouped_k7[0][:w], dummy_grouped_k7[1][:w], dummy_grouped_k7[2][:w])
        toks_gpu = mx.array([3001 + i for i in range(w)], dtype=mx.uint32)
        toks_np = np.array([[3001 + i for i in range(w)]], dtype=np.int64)
        mx.eval(toks_gpu)

        # 1. Embed
        t_embed = _bench_ms(
            lambda: k_embed.embed_rows(toks_gpu, model.model.embed_tokens, tile=fused.streams), warmup=4, iters=16
        )

        # 2. PLE (Layer 2)
        ple_cache = LinearCache()
        init_ple_hist = mx.array([[100, 200]], dtype=mx.uint32)
        init_ple_conv = mx.zeros((1, ple_layer.tail, h_w.shape[-1]), dtype=mx.bfloat16)
        mx.eval(init_ple_hist, init_ple_conv)

        def run_ple():
            ple_cache.history = init_ple_hist
            ple_cache.ple_conv = init_ple_conv
            return fused._ple(ple_layer, h_w, toks_gpu, ple_cache)

        t_ple = _bench_ms(run_ple, warmup=4, iters=16)

        # 3. 81x HyperConnections (40 plain + 40 grouped + 1 none)
        def run_hc_81():
            cur = h_w
            kept = []
            for idx, entry in enumerate(fused.layers):
                pend = ("plain", (pb_w,), inj_w) if idx not in (0, ple_idx) else ("none", (), None)
                cur, m1, j1 = fused._hc(cur, pend, entry["attn_hc"])
                cur, m2, j2 = fused._hc(cur, ("plain", (pb_w,), inj_w), entry["mlp_hc"])
                kept.extend((m1, j1, m2, j2))
            _, mixed, _ = fused._hc(cur, ("none", (), None), fused.mixer)
            kept.append(mixed)
            return kept

        # Realistic 40 plain + 40 grouped (k=7) + 1 none: force ALL 81 down/up kernels to evaluate
        def run_hc_81_grouped():
            cur = h_w
            kept = []
            for idx, entry in enumerate(fused.layers):
                pend = ("grouped", gb_w, inj_w) if idx not in (0, ple_idx) else ("none", (), None)
                cur, m1, j1 = fused._hc(cur, pend, entry["attn_hc"])
                cur, m2, j2 = fused._hc(cur, ("plain", (pb_w,), inj_w), entry["mlp_hc"])
                kept.extend((m1, j1, m2, j2))
            _, mixed, _ = fused._hc(cur, ("grouped", gb_w, inj_w), fused.mixer)
            kept.append(mixed)
            return kept

        t_hc_81 = _bench_ms(run_hc_81_grouped, warmup=3, iters=10)
        t_hc_plain = _bench_ms(run_hc_81, warmup=3, iters=10)

        # 4. 30x GDN (projections vs scan, write_mode=0 vs write_mode=1)
        def run_gdn_proj():
            outs = []
            for idx in gdn_indices:
                proj, _, g = fused.layers[idx]["gdn"]
                p = project(gx_w, proj)
                outs.append(project(p[:, :4096], g.out_proj))
            return outs

        def run_gdn_30(write_mode: int):
            outs = []
            for j, idx in enumerate(gdn_indices):
                proj, conv_w, g = fused.layers[idx]["gdn"]
                c = gdn_caches[j]
                p = project(gx_w, proj)
                o, co, so = k_gdn.gdn_step_opt(
                    p, first(c.conv), first(c.ssm), conv_w, g.A_log, g.dt_bias, g.norm.weight, fused.eps,
                    nk=cfg.linear_num_key_heads, nv=cfg.linear_num_value_heads,
                    dk=cfg.linear_key_head_dim, dv=cfg.linear_value_head_dim,
                    replay_rows=0, write_mode=write_mode,
                )
                outs.extend((project(o, g.out_proj), co, so))
            return outs

        t_gdn_proj = _bench_ms(run_gdn_proj, warmup=3, iters=10)
        t_gdn_wm0 = _bench_ms(lambda: run_gdn_30(0), warmup=3, iters=10)
        t_gdn_wm1 = _bench_ms(lambda: run_gdn_30(1), warmup=3, iters=10)

        # 5. 10x QSA (short ctx=128 vs long ctx=4096)
        def run_qsa_10(ctx_len: int, caches_q: list[AttentionCache], submode: str = "full"):
            outs = []
            positions = fused._positions(ctx_len, w)
            ends = [ctx_len + r + 1 for r in range(w)]
            complete = [e // cfg.indexer_compress_ratio for e in ends]
            for j, idx in enumerate(qsa_indices):
                proj, q_sc, k_sc, iq_sc, _, a = fused.layers[idx]["attn"]
                c = caches_q[j]
                p = project(qx_w, proj)
                if submode == "proj":
                    outs.append(project(p[:, :4096], a.o_proj))
                    continue
                q, k, iq = k_attn.attn_prep(
                    p, positions, q_sc, k_sc, iq_sc, fused.eps,
                    q_heads=cfg.num_attention_heads, kv_heads=cfg.num_key_value_heads,
                    head_dim=cfg.head_dim, index_heads=cfg.indexer_n_heads,
                    index_dim=cfg.indexer_head_dim, rotary_dim=cfg.rotary_dim, base=cfg.rope_theta,
                )
                top = a.indexer.top_blocks
                ids = (
                    k_attn.index_select(iq, first(c.pooled), complete, ends, top=top)
                    if complete[-1] > top else None
                )
                if submode == "prep_select":
                    outs.append(ids if ids is not None else q)
                    continue
                sparse = [cc > top for cc in complete]
                counts = [cfg.indexer_compress_ratio * top + e - cfg.indexer_compress_ratio * cc if sp else e
                          for e, cc, sp in zip(ends, complete, sparse)]
                gated = k_attn.attention_rows(
                    q, c.keys, c.values, counts, ids, sparse, a.scale, parts=16, gate=p
                )
                outs.append(project(gated, a.o_proj))
            return outs

        t_qsa_proj = _bench_ms(lambda: run_qsa_10(128, qsa_caches_128, "proj"), warmup=3, iters=10)
        t_qsa_128 = _bench_ms(lambda: run_qsa_10(128, qsa_caches_128, "full"), warmup=3, iters=10)
        t_qsa_4096 = _bench_ms(lambda: run_qsa_10(4096, qsa_caches_4096, "full"), warmup=3, iters=10)

        # 6. 40x MoE for top_k = 7 (Mode B), 6 (Mode C), 8 (ref) + router breakdown
        def run_moe_router():
            outs = []
            for idx, entry in enumerate(fused.layers):
                _, rr = entry["moe"]
                outs.append(k_exp.router(acts["moe_x_16"][idx][:w], rr, split=True))
            return outs

        def run_moe_40(tk: int):
            outs = []
            for idx, entry in enumerate(fused.layers):
                moe, rr = entry["moe"]
                x = acts["moe_x_16"][idx][:w]
                lg = k_exp.router(x, rr, split=True)
                sw, se = moe.switch_mlp, moe.shared_expert
                _, br = k_exp.moe_forward(
                    x, lg, tk, cfg.num_experts, sw.gate_proj, sw.up_proj, sw.down_proj,
                    (se.gate_proj, se.up_proj, se.down_proj), norm_top_k=cfg.num_experts_per_tok,
                )
                outs.append(br[0])
            return outs

        t_moe_router = _bench_ms(run_moe_router, warmup=3, iters=10)
        t_moe_k7 = _bench_ms(lambda: run_moe_40(7), warmup=3, iters=10)
        t_moe_k6 = _bench_ms(lambda: run_moe_40(6), warmup=3, iters=10)
        t_moe_k8 = _bench_ms(lambda: run_moe_40(8), warmup=3, iters=10)

        # 7. LM Head (R15 m2_2b_rerank vs stock 4-bit lane_qmm + argmax)
        h_lm = acts["gdn_x_16"][:w]
        t_lm_r15 = _bench_ms(lambda: runtime.head_greedy_stage1(h_lm)[0], warmup=4, iters=16)
        t_lm_stock = _bench_ms(lambda: mx.argmax(runtime.head(h_lm[None]), axis=-1), warmup=3, iters=10)

        # 8. MTP Draft (parallel speculate at W rows, and R=1 sequential chain step)
        mtp_streams_w = acts["h_16"][:w]
        mtp_toks_w = mx.array([3001 + i for i in range(w)], dtype=mx.uint32)
        mx.eval(mtp_toks_w)

        def run_mtp_step_only(toks, strms):
            mtp_cache.offset = 128
            mixed_m, out_m = runtime._mtp_step(toks, strms, mtp_cache)
            return mixed_m

        def run_mtp_with_head(toks, strms):
            mtp_cache.offset = 128
            mixed_m, _ = runtime._mtp_step(toks, strms, mtp_cache)
            return runtime._draft_draw(mixed_m, None, [129 + i for i in range(int(strms.shape[0]))])

        t_mtp_layer_w = _bench_ms(lambda: run_mtp_step_only(mtp_toks_w, mtp_streams_w), warmup=4, iters=16)
        t_mtp_full_w = _bench_ms(lambda: run_mtp_with_head(mtp_toks_w, mtp_streams_w), warmup=4, iters=16)
        if w == 1:
            t_mtp_layer_r1 = t_mtp_layer_w
            t_mtp_full_r1 = t_mtp_full_w
            t_dhead_r1 = _bench_ms(
                lambda: runtime._draft_draw(acts["gdn_x_16"][:1][None], None, [130]), warmup=4, iters=16
            )

        # 9. Full 40-layer FusedDecode forward (Mode B k=7 and Mode C k=6) + pure Python graph-build time
        base_cache = runtime.make_cache()[: runtime.layer_count]
        _ = runtime.hidden(np.array([[3001, 3002, 3003, 3004]], dtype=np.int64), base_cache)
        mx.eval(*[s for c in base_cache for s in c.state])
        # Materialize GDN state so rollback path stays clean across repeats
        for c in base_cache:
            if hasattr(c, "materialize"):
                c.materialize()
                mx.eval(*c.state)

        from tensorfold.engine.lane_engine import LaneEngine

        def run_full_40(tk: int) -> dict[str, Any]:
            fused.r14_topk_a0 = tk
            # Measure pipelined vs no-eval graph build
            times = []
            build_times = []
            for it in range(10):
                c_copy = LaneEngine.copy_single_cache(base_cache)
                mx.eval(*[s for c in c_copy for s in c.state])
                mx.synchronize()
                t0 = time.perf_counter()
                out = fused(toks_gpu.reshape(1, -1), c_copy)
                t_built = time.perf_counter()
                mx.eval(out)
                mx.synchronize()
                t_end = time.perf_counter()
                if it >= 2:
                    times.append((t_end - t0) * 1e3)
                    build_times.append((t_built - t0) * 1e3)
            return {
                "median_ms": round(statistics.median(times), 3),
                "min_ms": round(min(times), 3),
                "python_build_median_ms": round(statistics.median(build_times), 3),
            }

        t_full_k7 = run_full_40(7)
        t_full_k6 = run_full_40(6)

        # Pure eval_every=0 CPU enqueue time (at W=1 and W=w)
        prev_ee = fused.eval_every
        fused.eval_every = 0
        c_tmp = LaneEngine.copy_single_cache(base_cache)
        mx.eval(*[s for c in c_tmp for s in c.state])
        mx.synchronize()
        t_enq_start = time.perf_counter()
        _out_lazy = fused(toks_gpu.reshape(1, -1), c_tmp)
        t_enq_ms = (time.perf_counter() - t_enq_start) * 1e3
        mx.eval(_out_lazy)
        mx.synchronize()
        fused.eval_every = prev_ee
        fused.r14_topk_a0 = 7

        # Assemble active-bytes roofline per stage for Mode B (k=7) and Mode C (k=6)
        ab_k7 = stage_active_bytes(
            ckpt, top_k=7, rows=w, context_len=128,
            unique_experts=emp_u["k7"][str(w)]["empirical_unique_mean"],
            gdn_write_state=(w == 1),
        )
        ab_k6 = stage_active_bytes(
            ckpt, top_k=6, rows=w, context_len=128,
            unique_experts=emp_u["k6"][str(w)]["empirical_unique_mean"],
            gdn_write_state=(w == 1),
        )
        ab_4k = stage_active_bytes(ckpt, top_k=7, rows=w, context_len=4096)

        gdn_ms = t_gdn_wm1["median_ms"] if w == 1 else t_gdn_wm0["median_ms"]
        sum_stages_k7 = (
            t_embed["median_ms"] + t_ple["median_ms"] + t_hc_81["median_ms"]
            + gdn_ms + t_qsa_128["median_ms"] + t_moe_k7["median_ms"]
        )
        sum_stages_k6 = (
            t_embed["median_ms"] + t_ple["median_ms"] + t_hc_81["median_ms"]
            + gdn_ms + t_qsa_128["median_ms"] + t_moe_k6["median_ms"]
        )

        stages_k7 = [
            compute_roofline_metrics("embed", ab_k7["embed"], t_embed["median_ms"], live_dram_gbs=dram_live_gbs),
            compute_roofline_metrics("ple_layer2", ab_k7["ple"], t_ple["median_ms"], live_dram_gbs=dram_live_gbs),
            compute_roofline_metrics("hc_81x", ab_k7["hc_81x"], t_hc_81["median_ms"], live_dram_gbs=dram_live_gbs),
            compute_roofline_metrics("gdn_30x", ab_k7["gdn_30x"], gdn_ms, live_dram_gbs=dram_live_gbs),
            compute_roofline_metrics("qsa_10x_128", ab_k7["qsa_10x"], t_qsa_128["median_ms"], live_dram_gbs=dram_live_gbs),
            compute_roofline_metrics("qsa_10x_4096", ab_4k["qsa_10x"], t_qsa_4096["median_ms"], live_dram_gbs=dram_live_gbs),
            compute_roofline_metrics("moe_40x_k7", ab_k7["moe_40x"], t_moe_k7["median_ms"], live_dram_gbs=dram_live_gbs),
            compute_roofline_metrics("lm_head_r15", ab_k7["lm_head"], t_lm_r15["median_ms"], live_dram_gbs=dram_live_gbs),
            compute_roofline_metrics("mtp_1step_w", ab_k7["mtp_1step_total"], t_mtp_full_w["median_ms"], live_dram_gbs=dram_live_gbs),
        ]

        window_table[str(w)] = {
            "width": w,
            "unique_experts": {k: emp_u[k][str(w)] for k in ("k6", "k7", "k8")},
            "timings_ms": {
                "embed": t_embed,
                "ple": t_ple,
                "hc_81x_grouped": t_hc_81,
                "hc_81x_plain": t_hc_plain,
                "gdn_proj_30x": t_gdn_proj,
                "gdn_30x_wm0": t_gdn_wm0,
                "gdn_30x_wm1": t_gdn_wm1,
                "qsa_proj_10x": t_qsa_proj,
                "qsa_10x_ctx128": t_qsa_128,
                "qsa_10x_ctx4096": t_qsa_4096,
                "moe_router_40x": t_moe_router,
                "moe_40x_k7": t_moe_k7,
                "moe_40x_k6": t_moe_k6,
                "moe_40x_k8": t_moe_k8,
                "lm_head_r15": t_lm_r15,
                "lm_head_stock": t_lm_stock,
                "mtp_layer_w": t_mtp_layer_w,
                "mtp_full_w": t_mtp_full_w,
                "full_40l_k7": t_full_k7,
                "full_40l_k6": t_full_k6,
                "sum_isolated_backbone_k7_ms": round(sum_stages_k7, 3),
                "sum_isolated_backbone_k6_ms": round(sum_stages_k6, 3),
                "pipeline_dispatch_delta_k7_ms": round(t_full_k7["median_ms"] - sum_stages_k7, 3),
                "pipeline_dispatch_delta_k6_ms": round(t_full_k6["median_ms"] - sum_stages_k6, 3),
                "pure_python_graph_build_ms": round(t_enq_ms, 3),
            },
            "roofline_k7": stages_k7,
            "roofline_k6_moe": compute_roofline_metrics(
                "moe_40x_k6", ab_k6["moe_40x"], t_moe_k6["median_ms"], live_dram_gbs=dram_live_gbs
            ),
        }

    # Add isolated R=1 MTP breakdown
    mtp_r1_breakdown = {
        "mtp_blk40_r1_ms": t_mtp_layer_r1,
        "mtp_draft_head_r1_ms": t_dhead_r1,
        "mtp_total_r1_ms": t_mtp_full_r1,
        "mtp_blk40_roofline": compute_roofline_metrics(
            "mtp_blk40_r1", stage_active_bytes(ckpt, rows=1)["mtp_backbone"],
            t_mtp_layer_r1["median_ms"], live_dram_gbs=dram_live_gbs,
        ),
        "mtp_dhead_roofline": compute_roofline_metrics(
            "mtp_draft_head_r1", stage_active_bytes(ckpt, rows=1)["mtp_draft_head"],
            t_dhead_r1["median_ms"], live_dram_gbs=dram_live_gbs,
        ),
    }

    return {
        "empirical_unique_experts": emp_u,
        "mtp_r1_breakdown": mtp_r1_breakdown,
        "windows": window_table,
    }


# ---------------------------------------------------------------------------
# 4. Live Speculative Round Profiling (Unperturbed + Phase-Synced Breakdown)
# ---------------------------------------------------------------------------
def profile_live_rounds(runtime: Any, tok: Any, *, top_k: int) -> dict[str, Any]:
    """Run greedy generation on SPEED_WORKLOADS with Mode B/C LaneEngine to capture live round telemetry."""
    import mlx.core as mx
    from tensorfold.engine.hybrid_draft import HybridNGramProposer
    from tensorfold.engine.lane_engine import LaneEngine, LaneStream
    from tensorfold.engine.prefill_plan import PrefillPlan, message_markers

    from tensorfold.server.text import eos_ids_of

    runtime.fused.r14_topk_a0 = top_k
    openers, assistant = message_markers(tok)
    eos_ids = eos_ids_of(tok)
    plan = PrefillPlan(4096, openers, 256, assistant)

    def run_pass(instrumented: bool) -> dict[str, Any]:
        engine = LaneEngine(runtime, max_rows=16, max_draft=15, prefill_plan=plan)
        phase_totals = {
            "verify_backbone_ms": 0.0,
            "lm_head_ms": 0.0,
            "mtp_speculate_ms": 0.0,
            "host_overlap_prep_ms": 0.0,
            "gpu_wait_read_ms": 0.0,
            "keep_rows_ms": 0.0,
            "mtp_settle_ms": 0.0,
        }
        orig_fns: dict[str, Any] = {}
        recording = [False]

        if instrumented:
            orig_hidden = runtime.hidden
            orig_head = runtime.head_greedy_stage1
            orig_spec = runtime.speculate
            orig_prep = runtime.prepare_settle
            orig_keep = runtime.keep_rows
            orig_settle = runtime.settle
            orig_settle_p = runtime.settle_prefix
            orig_cont = runtime.continue_settle
            orig_unspec = runtime.unspeculate

            def wrap_sync(key: str, fn):
                def inner(*args, **kwargs):
                    if not recording[0]:
                        return fn(*args, **kwargs)
                    t0 = time.perf_counter()
                    res = fn(*args, **kwargs)
                    if isinstance(res, tuple):
                        arrs = [a for a in res if isinstance(a, mx.array)]
                        if arrs:
                            mx.eval(*arrs)
                    elif isinstance(res, mx.array):
                        mx.eval(res)
                    mx.synchronize()
                    phase_totals[key] += (time.perf_counter() - t0) * 1e3
                    return res
                return inner

            orig_fns = {
                "hidden": orig_hidden, "head_greedy_stage1": orig_head, "speculate": orig_spec,
                "prepare_settle": orig_prep, "keep_rows": orig_keep, "settle": orig_settle,
                "settle_prefix": orig_settle_p, "continue_settle": orig_cont, "unspeculate": orig_unspec,
            }
            runtime.hidden = wrap_sync("verify_backbone_ms", orig_hidden)
            runtime.head_greedy_stage1 = wrap_sync("lm_head_ms", orig_head)
            runtime.speculate = wrap_sync("mtp_speculate_ms", orig_spec)
            runtime.prepare_settle = wrap_sync("host_overlap_prep_ms", orig_prep)
            runtime.keep_rows = wrap_sync("keep_rows_ms", orig_keep)
            runtime.settle = wrap_sync("mtp_settle_ms", orig_settle)
            runtime.settle_prefix = wrap_sync("mtp_settle_ms", orig_settle_p)
            runtime.continue_settle = wrap_sync("mtp_settle_ms", orig_cont)
            runtime.unspeculate = wrap_sync("keep_rows_ms", orig_unspec)

        workloads_out = []
        try:
            for w in SPEED_WORKLOADS:
                # For phase-synced breakdown, use 64 tokens per workload (still full 4059-tok prompt on long_ctx_qa)
                max_new = 64 if instrumented else int(w["max_tokens"])
                pids = [int(t) for t in tok.encode(w["prompt"], add_special_tokens=False)]
                prop = HybridNGramProposer(min_match=4, tokenizer=tok)
                stream = LaneStream(
                    stream_id=w["id"], prompt_ids=pids, max_new_tokens=max_new,
                    eos_ids=eos_ids, proposer=prop,
                )
                engine.reset()
                engine.round_stats.clear()
                recording[0] = False
                t_pre0 = time.perf_counter()
                engine.add_stream(stream)
                t_pre1 = time.perf_counter()
                recording[0] = True
                t_dec0 = time.perf_counter()
                engine.run()
                t_dec1 = time.perf_counter()
                recording[0] = False

                dec_toks = max(len(stream.emitted) - 1, 1)
                dec_s = max(t_dec1 - t_dec0, 1e-6)
                rounds = max(stream.rounds, 1)
                rstats = engine.round_stats
                mean_rows = sum(r.width for r in rstats) / len(rstats) if rstats else 1.0
                workloads_out.append({
                    "id": w["id"],
                    "prompt_tokens": len(pids),
                    "emitted_tokens": len(stream.emitted),
                    "prefill_ms": round((t_pre1 - t_pre0) * 1e3, 2),
                    "prefill_tps": round(len(pids) / max(t_pre1 - t_pre0, 1e-6), 2),
                    "decode_tps": round(dec_toks / dec_s, 2),
                    "rounds": stream.rounds,
                    "drafted": stream.drafted,
                    "accepted": stream.accepted,
                    "acceptance_rate": round(stream.accepted / max(stream.drafted, 1), 4),
                    "tokens_per_round": round(len(stream.emitted) / rounds, 3),
                    "decode_tokens_per_round": round(dec_toks / rounds, 3),
                    "mean_verify_rows": round(mean_rows, 3),
                    "mean_round_ms": round((dec_s * 1e3) / rounds, 3),
                })
                engine.release_rounds()
        finally:
            for k_fn, fn in orig_fns.items():
                setattr(runtime, k_fn, fn)

        total_rounds = sum(x["rounds"] for x in workloads_out) or 1
        total_emitted = sum(x["emitted_tokens"] for x in workloads_out)
        total_decode_emitted = sum(max(x["emitted_tokens"] - 1, 0) for x in workloads_out)
        total_drafted = sum(x["drafted"] for x in workloads_out)
        total_accepted = sum(x["accepted"] for x in workloads_out)
        avg_dec = round(statistics.mean(x["decode_tps"] for x in workloads_out), 2)
        weighted_rows = sum(x["mean_verify_rows"] * x["rounds"] for x in workloads_out) / total_rounds
        weighted_round_ms = sum(x["mean_round_ms"] * x["rounds"] for x in workloads_out) / total_rounds

        summary: dict[str, Any] = {
            "top_k": top_k,
            "avg_decode_tps": avg_dec,
            "total_rounds": total_rounds,
            "total_emitted_tokens": total_emitted,
            "tokens_per_round": round(total_emitted / total_rounds, 3),
            "decode_tokens_per_round": round(total_decode_emitted / total_rounds, 3),
            "acceptance_rate": round(total_accepted / max(total_drafted, 1), 4),
            "mean_verify_rows": round(weighted_rows, 3),
            "mean_round_ms": round(weighted_round_ms, 3),
            "workloads": workloads_out,
        }
        if instrumented:
            per_round_phases = {k: round(v / total_rounds, 3) for k, v in phase_totals.items()}
            sum_phases = sum(per_round_phases.values())
            per_round_phases["sum_gpu_phases_ms"] = round(sum_phases, 3)
            per_round_phases["host_python_residual_ms"] = round(max(0.0, weighted_round_ms - sum_phases), 3)
            summary["per_round_synced_phases_ms"] = per_round_phases
        return summary

    unperturbed = run_pass(instrumented=False)
    synced = run_pass(instrumented=True)

    # Estimate overlapped real host+sync overhead = unperturbed_round_ms - sum_gpu_phases_ms (wait: synced adds sync stalls!)
    # Better: compare unperturbed_round_ms against sum(verify + lm_head + speculate + settle) from isolated W_avg!
    return {
        "unperturbed": unperturbed,
        "phase_synced": synced,
    }


def run_profiler(model_dir: Path, out_path: Path) -> dict[str, Any]:
    _configure_serve_env()
    # Set Mode B top_k=7 as initial load mode
    os.environ["TF_R14_TOPK_A0"] = "7"

    t_start = time.perf_counter()
    ckpt = inspect_checkpoint_tensors(model_dir)
    hw = _hardware_manifest()

    import mlx.core as mx
    from tensorfold.families.qwen4_exp import runtime as q4_rt
    from tensorfold.server.memory_budget import PROCESS_BYTES, configure_mlx
    from tensorfold.server.residency import unwire, wire_resident

    memory_limit = configure_mlx(mx, 8 * 1024**3, fraction=0.78)
    print(f"[roofline] Hardware: {hw['hw_model']} | {hw['os']} | MLX {hw['mlx_version']}", flush=True)
    print("[roofline] Running Metal 4 DRAM & SLC bandwidth calibration...", flush=True)
    bw = measure_memory_roofline()
    print(f"[roofline] Live DRAM={bw['measured_dram_gb_s']} GB/s (ref={REF_DRAM_GBS}) | "
          f"SLC={bw['measured_slc_tb_s']} TB/s", flush=True)

    print(f"[roofline] Loading model from {model_dir}...", flush=True)
    t_load0 = time.perf_counter()
    runtime, tok = q4_rt.load(model_dir, drafts=5)
    runtime.release_rounds()
    wired = wire_resident(mx, memory_limit - PROCESS_BYTES)
    load_s = round(time.perf_counter() - t_load0, 2)
    print(f"[roofline] Loaded in {load_s}s | wired={wired/1024**3:.2f} GiB | "
          f"active={mx.get_active_memory()/1024**3:.2f} GiB", flush=True)

    try:
        mx.reset_peak_memory()
        acts = _capture_real_activations(runtime, tok)
        isolated = profile_isolated_stages(
            runtime, acts, ckpt, dram_live_gbs=bw["measured_dram_gb_s"], widths=(1, 2, 4, 6, 8, 16)
        )
        live_mode_b = profile_live_rounds(runtime, tok, top_k=7)
        live_mode_c = profile_live_rounds(runtime, tok, top_k=6)

        # Build ranked bottleneck views:
        #   1) W=1 single-token forward + 1-step MTP
        #   2) W=6 speculative round (Mode B top_k=7) including sequential MTP chain + host dispatch
        w1_k7 = isolated["windows"]["1"]
        w6_k7 = isolated["windows"]["6"]
        w6_k6 = isolated["windows"]["6"]
        mtp_r1 = isolated["mtp_r1_breakdown"]

        # Unperturbed live round metrics for Mode B
        lb_u = live_mode_b["unperturbed"]
        lc_u = live_mode_c["unperturbed"]
        lb_tpr = lb_u["tokens_per_round"]
        lc_tpr = lc_u["tokens_per_round"]

        # In a live speculative round of Mode B:
        #   - Backbone verify at W≈6 (6 stages: embed, ple, hc_81x, gdn_30x, qsa_10x_128, moe_40x_k7)
        #   - LM head verify (R15) at W≈6
        #   - MTP parallel speculate(W) + sequential settle chain (~4 steps at R=1)
        #   - Host dispatch + Python/MLX buffer + sync/rollback overhead = live_round_ms - (full_40l_W6 + lm_head + mtp_chain)
        w6_full_ms = w6_k7["timings_ms"]["full_40l_k7"]["median_ms"]
        w6_lm_ms = w6_k7["timings_ms"]["lm_head_r15"]["median_ms"]
        w6_spec_ms = w6_k7["timings_ms"]["mtp_full_w"]["median_ms"]
        mtp_seq_ms = mtp_r1["mtp_total_r1_ms"]["median_ms"]
        # Drafts per round ≈ 5 (1 from speculate + ~4 sequential steps, minus hybrid skips)
        avg_drafts_per_round_b = sum(x["drafted"] for x in lb_u["workloads"]) / max(lb_u["total_rounds"], 1)
        seq_mtp_steps_b = max(0.0, avg_drafts_per_round_b - 1.0)
        est_mtp_chain_ms_b = seq_mtp_steps_b * mtp_seq_ms
        # Also get phase-synced keep_rows / prepare_settle
        sync_b = live_mode_b["phase_synced"]["per_round_synced_phases_ms"]
        gpu_compute_round_b = w6_full_ms + w6_lm_ms + w6_spec_ms + est_mtp_chain_ms_b
        host_sync_overhead_b = max(0.0, lb_u["mean_round_ms"] - gpu_compute_round_b)

        # Normalize W=6 speculative round stages into BOTH ms/round and effective ms/token
        round_stages_b = []
        for s in w6_k7["roofline_k7"]:
            if s["stage"] in ("qsa_10x_4096", "mtp_1step_w"):
                continue
            round_stages_b.append({
                **s,
                "ms_per_token": round(s["measured_ms"] / lb_tpr, 3),
                "excess_ms_per_token": round(s["excess_506_ms"] / lb_tpr, 3),
            })
        # Add MTP Speculate(W=6) + MTP Chain(R=1 * seq_steps) + Host Dispatch/Sync Overhead
        ab_spec6 = stage_active_bytes(ckpt, top_k=7, rows=6)["mtp_1step_total"]
        round_stages_b.append({
            **compute_roofline_metrics("mtp_speculate_w6", ab_spec6, w6_spec_ms, live_dram_gbs=bw["measured_dram_gb_s"]),
            "ms_per_token": round(w6_spec_ms / lb_tpr, 3),
            "excess_ms_per_token": round((w6_spec_ms - (ab_spec6 / (REF_DRAM_GBS * 1e9)) * 1e3) / lb_tpr, 3),
        })
        ab_chain = seq_mtp_steps_b * stage_active_bytes(ckpt, rows=1)["mtp_1step_total"]
        chain_m = compute_roofline_metrics(
            f"mtp_chain_r1_x{seq_mtp_steps_b:.1f}", ab_chain, est_mtp_chain_ms_b, live_dram_gbs=bw["measured_dram_gb_s"]
        )
        round_stages_b.append({
            **chain_m,
            "ms_per_token": round(est_mtp_chain_ms_b / lb_tpr, 3),
            "excess_ms_per_token": round(chain_m["excess_506_ms"] / lb_tpr, 3),
        })
        host_m = compute_roofline_metrics("host_dispatch_sync_rollback", 0.0, host_sync_overhead_b, live_dram_gbs=bw["measured_dram_gb_s"])
        round_stages_b.append({
            **host_m,
            "ms_per_token": round(host_sync_overhead_b / lb_tpr, 3),
            "excess_ms_per_token": round(host_m["excess_506_ms"] / lb_tpr, 3),
        })

        # Also W=1 pure single-token ranking
        w1_stages = [s for s in w1_k7["roofline_k7"] if s["stage"] != "qsa_10x_4096"]
        w1_ranked = rank_bottlenecks(w1_stages)
        round_ranked_b = rank_bottlenecks(round_stages_b)

        peak_b = int(mx.get_peak_memory())
        active_b = int(mx.get_active_memory())

        report = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_s": round(time.perf_counter() - t_start, 2),
            "load_time_s": load_s,
            "hardware": hw,
            "checkpoint": ckpt,
            "memory_bandwidth": bw,
            "metal_memory": {
                "wired_gib": round(wired / (1024**3), 3),
                "active_gib": round(active_b / (1024**3), 3),
                "peak_gib": round(peak_b / (1024**3), 3),
                "active_gb": round(active_b / 1e9, 3),
                "peak_gb": round(peak_b / 1e9, 3),
            },
            "isolated_stages": isolated,
            "live_rounds": {
                "mode_b_k7": live_mode_b,
                "mode_c_k6": live_mode_c,
                "mode_b_round_reconciliation": {
                    "live_mean_round_ms": lb_u["mean_round_ms"],
                    "tokens_per_round": lb_tpr,
                    "mean_verify_rows": lb_u["mean_verify_rows"],
                    "avg_drafts_per_round": round(avg_drafts_per_round_b, 3),
                    "seq_mtp_steps_per_round": round(seq_mtp_steps_b, 3),
                    "w6_full_40l_ms": w6_full_ms,
                    "w6_lm_head_ms": w6_lm_ms,
                    "w6_mtp_speculate_ms": w6_spec_ms,
                    "est_mtp_chain_ms": round(est_mtp_chain_ms_b, 3),
                    "est_host_dispatch_sync_ms": round(host_sync_overhead_b, 3),
                    "synced_prepare_settle_ms": sync_b["host_overlap_prep_ms"],
                    "synced_keep_rows_ms": sync_b["keep_rows_ms"],
                },
                "mode_c_summary": {
                    "live_mean_round_ms": lc_u["mean_round_ms"],
                    "tokens_per_round": lc_tpr,
                    "avg_decode_tps": lc_u["avg_decode_tps"],
                },
            },
            "bottlenecks_w1_mode_b": w1_ranked,
            "bottlenecks_spec_round_mode_b": round_ranked_b,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2))
        print(f"[roofline] Saved full roofline report -> {out_path}", flush=True)
        return report
    finally:
        unwire(mx)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "q1_roofline_m5_mbp.json")
    ap.add_argument("--audit-only", action="store_true", help="Run CPU safetensors byte audit only (no GPU)")
    args = ap.parse_args()

    if args.audit_only:
        ckpt = inspect_checkpoint_tensors(args.model_dir)
        ab = {
            "w1_k7": stage_active_bytes(ckpt, top_k=7, rows=1, context_len=128),
            "w1_k6": stage_active_bytes(ckpt, top_k=6, rows=1, context_len=128),
            "w6_k7": stage_active_bytes(ckpt, top_k=7, rows=6, context_len=128),
            "w6_k6": stage_active_bytes(ckpt, top_k=6, rows=6, context_len=128),
            "w1_k7_4k": stage_active_bytes(ckpt, top_k=7, rows=1, context_len=4096),
        }
        print(json.dumps({"checkpoint": ckpt, "active_bytes": ab}, indent=2))
        return

    run_profiler(args.model_dir, args.out)


if __name__ == "__main__":
    main()
