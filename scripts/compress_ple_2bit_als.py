#!/usr/bin/env python3
"""Build a compressed PLE MLX checkpoint by symlinking unchanged shards 1..9 and writing quantized PLE shards 10..17.

Reads directly from the higher-precision GGUF Q5_0 PLE table (avoiding double quantization from 4-bit MLX)
and uses libals_ple_quant.dylib (multi-threaded GCD C) for fast CPU quantization with zero GPU lock.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
from convert_gguf_to_mlx import GGMLDequantizer, parse_gguf

GGUF_PATH = Path(os.environ.get("QWEN4_GGUF_PATH", str(REPO_ROOT / "weights" / "Qwen4-35B-A3B-Q4_K_M.gguf")))
BASE_MLX_DIR = Path(os.environ.get("QWEN4_BASE_MLX_DIR", str(REPO_ROOT / "weights" / "qwen4-35b-a3b-mlx-4bit")))
LIB_PATH = Path(os.environ.get("LIBALS_PLE_QUANT_PATH", str(REPO_ROOT / "csrc" / "libals_ple_quant.dylib")))

SYMLINK_FILES = [
    *[f"model-{i:05d}-of-00017.safetensors" for i in range(1, 10)],
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
]


def save_safetensors_raw(path: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> int:
    """Write safetensors directly from NumPy arrays with explicit safetensors dtype tags (zero GPU/MLX usage)."""
    header: dict[str, dict] = {}
    offset = 0
    ordered: list[np.ndarray] = []
    for name, (dtype_tag, arr) in tensors.items():
        c_arr = np.ascontiguousarray(arr)
        nbytes = int(c_arr.nbytes)
        header[name] = {
            "dtype": dtype_tag,
            "shape": list(c_arr.shape),
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
        ordered.append(c_arr)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # Pad header to 8-byte alignment with spaces (valid JSON whitespace, aligns tensor data for mmap!)
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for c_arr in ordered:
            f.write(memoryview(c_arr).cast("B"))
    return path.stat().st_size


def load_quant_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(LIB_PATH))
    lib.quantize_ple_shard.argtypes = [
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    return lib


def build_checkpoint(
    out_dir: Path,
    bits: int,
    group_size: int,
    method: str = "als",
    n_iters: int = 6,
    scale_mult: float = 1.0,
) -> dict:
    assert bits in (2, 3, 4), f"Unsupported bits={bits}"
    assert group_size in (32, 64, 128), f"Unsupported group_size={group_size}"
    assert method in ("minmax", "als"), f"Unsupported method={method}"

    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Symlink unchanged backbone shards (1..9) + tokenizer/template files
    for fname in SYMLINK_FILES:
        src = BASE_MLX_DIR / fname
        dst = out_dir / fname
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.symlink_to(src)

    # 2. Write config.json with per-module quantization overrides for all 128 PLE shards
    cfg = json.loads((BASE_MLX_DIR / "config.json").read_text())
    n_ple_shards = int(cfg["split_ngram_parts"])
    assert n_ple_shards == 128
    ple_layer_0 = int(cfg["ple_layer_ids"][0]) - 1
    override_spec = {"bits": bits, "group_size": group_size, "mode": "affine"}
    for qkey in ("quantization", "quantization_config"):
        if qkey in cfg and isinstance(cfg[qkey], dict):
            for sh in range(n_ple_shards):
                cfg[qkey][f"model.layers.{ple_layer_0}.ple.ple_embedding.ngram_embedding.shards.{sh}"] = dict(override_spec)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    # 3. Quantize & write PLE shards 10..17 directly from GGUF Q5_0
    lib = load_quant_lib()
    _, tmap, data_offset = parse_gguf(GGUF_PATH)
    ple_dims = tmap["per_layer_token_embd.weight"][0]
    assert ple_dims == (128, 160003584), f"Unexpected PLE dims: {ple_dims}"
    rows_per_shard = ple_dims[1] // n_ple_shards
    assert rows_per_shard == 1250028

    ple_prefix = f"language_model.model.layers.{ple_layer_0}.ple.ple_embedding.ngram_embedding"
    words_per_row = (128 * bits) // 32
    groups_per_row = 128 // group_size
    mode_int = 1 if method == "als" else 0

    dq = GGMLDequantizer(GGUF_PATH, tmap, data_offset, threads=12)
    ple_bytes_total = 0
    try:
        for f_idx in range(8):
            ts = time.perf_counter()
            tensors: dict[str, tuple[str, np.ndarray]] = {}
            for local_i in range(16):
                sh = f_idx * 16 + local_i
                arr = dq.read_q5_0_rows("per_layer_token_embd.weight", sh * rows_per_shard, rows_per_shard)
                w_np = np.empty((rows_per_shard, words_per_row), dtype=np.uint32)
                sc_np = np.empty((rows_per_shard, groups_per_row), dtype=np.uint16)
                bi_np = np.empty((rows_per_shard, groups_per_row), dtype=np.uint16)
                lib.quantize_ple_shard(
                    arr.ctypes.data, rows_per_shard, 128, bits, group_size,
                    mode_int, n_iters, ctypes.c_float(scale_mult),
                    w_np.ctypes.data, sc_np.ctypes.data, bi_np.ctypes.data,
                )
                del arr
                tensors[f"{ple_prefix}.shard_{sh}.weight"] = ("U32", w_np)
                tensors[f"{ple_prefix}.shard_{sh}.scales"] = ("BF16", sc_np)
                tensors[f"{ple_prefix}.shard_{sh}.biases"] = ("BF16", bi_np)
            out_file = out_dir / f"model-{10 + f_idx:05d}-of-00017.safetensors"
            sz = save_safetensors_raw(out_file, tensors)
            ple_bytes_total += sz
            print(f"[build {out_dir.name}] shard {10 + f_idx:2d}/17 ({bits}b-g{group_size} {method}) -> "
                  f"{sz / 1e9:.3f} GB ({time.perf_counter() - ts:.2f}s)", flush=True)
            del tensors
    finally:
        dq.close()

    # 4. Write model.safetensors.index.json with exact updated total_size
    base_idx = json.loads((BASE_MLX_DIR / "model.safetensors.index.json").read_text())
    total_size = sum((out_dir / f"model-{i:05d}-of-00017.safetensors").stat().st_size for i in range(1, 18))
    base_idx["metadata"] = {"total_size": total_size}
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(base_idx, indent=2) + "\n")

    elapsed = time.perf_counter() - t0
    info = {
        "out_dir": str(out_dir),
        "bits": bits,
        "group_size": group_size,
        "method": method,
        "n_iters": n_iters,
        "scale_mult": scale_mult,
        "ple_gb": round(ple_bytes_total / 1e9, 3),
        "ple_gib": round(ple_bytes_total / (1024**3), 3),
        "total_gb": round(total_size / 1e9, 3),
        "total_gib": round(total_size / (1024**3), 3),
        "build_s": round(elapsed, 2),
    }
    print(f"[build {out_dir.name}] DONE: PLE={info['ple_gb']} GB ({info['ple_gib']} GiB), "
          f"Total={info['total_gb']} GB ({info['total_gib']} GiB) in {elapsed:.1f}s", flush=True)
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bits", type=int, required=True, choices=[2, 3, 4])
    ap.add_argument("--group-size", type=int, required=True, choices=[32, 64, 128])
    ap.add_argument("--method", choices=["minmax", "als"], default="als")
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--scale-mult", type=float, default=1.0)
    args = ap.parse_args()
    build_checkpoint(args.out, args.bits, args.group_size, args.method, args.iters, args.scale_mult)


if __name__ == "__main__":
    main()
