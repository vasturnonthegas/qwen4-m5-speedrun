#!/usr/bin/env python3
"""Reusable 2-bit ALS PLE extractor, cache manager, and checkpoint splicer for Qwen4-35B-A3B.

Runs 100% on CPU (zero GPU lock / zero Metal VRAM allocation):
  1. `extract`: Extracts & caches the 6.40 GB 2-bit (group_size=64) ALS PLE n-gram table once to
     `~/.cache/qwen4/ple_2bit_als.safetensors` (lossless raw copy from an existing 2-bit ALS checkpoint,
     or CPU ALS quantization via `csrc/libals_ple_quant.dylib` from BF16/4-bit/3-bit PLE checkpoints).
     Optionally caches the frozen R16 v3 MTP head to `~/.cache/qwen4/mtp_r16_v3.safetensors`.
  2. `splice`: Splices the cached 2-bit ALS PLE table into any merged HF BF16, mlx_lm 4-bit, or
     TensorFold 4-bit Qwen4 checkpoint, updating `config.json` and `model.safetensors.index.json` so
     every fine-tuned checkpoint lands at ~28.87 GB (26.89 GiB) 100% GPU-resident on 48 GiB M5 Max.
  3. `verify`: Validates cache or checkpoint structural integrity, tensor shapes/dtypes, index totals,
     PLE hash constants, and 48 GiB M5 Max GPU-residency threshold.
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
C_SRC_PATH = REPO_ROOT / "csrc" / "als_ple_quant.c"
LIB_PATH = Path(os.environ.get("LIBALS_PLE_QUANT_PATH", str(REPO_ROOT / "csrc" / "libals_ple_quant.dylib")))

DEFAULT_CACHE_PATH = Path(
    os.environ.get("QWEN4_PLE_CACHE_PATH", "~/.cache/qwen4/ple_2bit_als.safetensors")
).expanduser()
DEFAULT_MTP_CACHE_PATH = Path(
    os.environ.get("QWEN4_MTP_CACHE_PATH", "~/.cache/qwen4/mtp_r16_v3.safetensors")
).expanduser()

# Default 48 GiB Apple M5 Max max_recommended_working_set_size (~37.44 GiB) * 0.75 threshold in bytes.
DEFAULT_M5_WORKING_SET_BYTES = int(37.44 * (1024**3) * 0.75)

_MASK64 = (1 << 64) - 1
_GOLDEN = 0x9E3779B97F4A7C15
_MIX1 = 0xBF58476D1CE4E5B9
_MIX2 = 0x94D049BB133111EB
_PRIME = 10007

_CENTERED_NORM_SUFFIXES = (
    ".attn_hyper_connection.hc_norm.weight",
    ".mlp_hyper_connection.hc_norm.weight",
    ".hyper_connection_mixer.hc_norm.weight",
    ".self_attn.q_norm.weight",
    ".self_attn.k_norm.weight",
    ".self_attn.indexer.q_layernorm.weight",
    ".self_attn.indexer.k_layernorm.weight",
    ".ple.norm_key.weight",
    ".ple.norm_query.weight",
    ".ple.norm_conv.weight",
    ".pre_fc_norm_embedding.weight",
    ".pre_fc_norm_hidden.weight",
)

_NGRAM_CONSTANTS = (
    "layer_multipliers",
    "ngram_heads_vocab_sizes",
    "ngram_heads_offsets",
)

_DTYPE_INFO: dict[str, tuple[np.dtype, int]] = {
    "BOOL": (np.dtype(np.bool_), 1),
    "U8": (np.dtype("<u1"), 1),
    "I8": (np.dtype("<i1"), 1),
    "I16": (np.dtype("<i2"), 2),
    "U16": (np.dtype("<u2"), 2),
    "BF16": (np.dtype("<u2"), 2),
    "F16": (np.dtype("<f2"), 2),
    "I32": (np.dtype("<i4"), 4),
    "U32": (np.dtype("<u4"), 4),
    "F32": (np.dtype("<f4"), 4),
    "I64": (np.dtype("<i8"), 8),
    "U64": (np.dtype("<u8"), 8),
    "F64": (np.dtype("<f8"), 8),
}

_COPY_SUPPORT_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "tokenizer.model",
)

_SHARD_KEY_RE = re.compile(
    r"^(?:model\.language_model\.|language_model\.model\.|language_model\.|model\.)?"
    r"layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.(weight|scales|biases)$"
)
_HEAD_KEY_RE = re.compile(
    r"^(?:model\.language_model\.|language_model\.model\.|language_model\.|model\.)?"
    r"layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\.(\d+)\.(weight|scales|biases)$"
)
_LAYER_IDX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_EXPERT_IDX_RE = re.compile(r"^(.*)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")


# ---------------------------------------------------------------------------
# CPU Numerical & C-ALS Library Helpers (Zero GPU Usage)
# ---------------------------------------------------------------------------
@contextlib.contextmanager
def _mlx_cpu_context():
    """Force MLX default device to CPU so zero Metal GPU memory is ever touched."""
    import mlx.core as mx

    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield mx
    finally:
        mx.set_default_device(prev)


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round float32 NumPy array to IEEE-754 bfloat16 bit-patterns (uint16) using RNE."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    nan_mask = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = ((u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.uint16)
    if np.any(nan_mask):
        rounded = np.where(nan_mask, ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16), rounded)
    return rounded


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Convert raw uint16 bfloat16 bit-patterns to float32 NumPy array."""
    return (np.ascontiguousarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def dequantize_affine_cpu_np(
    w_u32: np.ndarray,
    sc_u16: np.ndarray,
    bi_u16: np.ndarray,
    *,
    bits: int,
    group_size: int,
    bf16_round: bool = False,
) -> np.ndarray:
    """Dequantize MLX packed affine uint32 weights + BF16 scales/biases to float32 on CPU."""
    n_rows, w_cols = w_u32.shape
    dims = (w_cols * 32) // bits
    sc = bf16_u16_to_f32(sc_u16)
    bi = bf16_u16_to_f32(bi_u16)
    mask = np.uint32((1 << bits) - 1)
    if bits in (2, 4, 8):
        per_word = 32 // bits
        shifts = (np.arange(per_word, dtype=np.uint32) * bits).reshape(1, 1, per_word)
        q = ((w_u32[:, :, None] >> shifts) & mask).reshape(n_rows, dims).astype(np.float32)
    else:
        q = np.empty((n_rows, dims), dtype=np.float32)
        for d in range(dims):
            bit = d * bits
            word = bit >> 5
            shift = bit & 31
            val = w_u32[:, word] >> np.uint32(shift)
            if shift + bits > 32:
                val = val | (w_u32[:, word + 1] << np.uint32(32 - shift))
            q[:, d] = (val & mask).astype(np.float32)
    sc_full = np.repeat(sc, group_size, axis=1)
    bi_full = np.repeat(bi, group_size, axis=1)
    if bf16_round:
        prod = bf16_u16_to_f32(f32_to_bf16_u16(sc_full * q))
        return bf16_u16_to_f32(f32_to_bf16_u16(prod + bi_full))
    return q * sc_full + bi_full


def quantize_affine_cpu(
    arr: np.ndarray, dtype_tag: str, *, bits: int, group_size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize a 2D/3D weight matrix using MLX affine quantization strictly on CPU."""
    with _mlx_cpu_context() as mx:
        if dtype_tag == "BF16":
            w_mx = mx.array(np.ascontiguousarray(arr, dtype=np.uint16)).view(mx.bfloat16)
        elif dtype_tag == "F16":
            w_mx = mx.array(np.ascontiguousarray(arr, dtype=np.float16)).astype(mx.bfloat16)
        elif dtype_tag == "F32":
            w_mx = mx.array(np.ascontiguousarray(arr, dtype=np.float32)).astype(mx.bfloat16)
        else:
            raise ValueError(f"Cannot quantize tensor of dtype {dtype_tag}")
        wq, sc, bi = mx.quantize(w_mx, group_size=group_size, bits=bits, stream=mx.cpu)
        mx.eval(wq, sc, bi)
        return (
            np.array(wq, dtype=np.uint32, copy=True),
            np.array(sc.view(mx.uint16), dtype=np.uint16, copy=True),
            np.array(bi.view(mx.uint16), dtype=np.uint16, copy=True),
        )


def ensure_quant_lib(lib_path: Path = LIB_PATH) -> ctypes.CDLL:
    """Load `libals_ple_quant.dylib`, compiling `csrc/als_ple_quant.c` on demand if missing."""
    if not lib_path.is_file():
        if not C_SRC_PATH.is_file():
            raise FileNotFoundError(f"Missing C ALS quantizer source: {C_SRC_PATH}")
        lib_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = ["clang", "-O3", "-mcpu=native", "-shared", "-fPIC", "-o", str(lib_path), str(C_SRC_PATH), "-lm"]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Failed compiling {C_SRC_PATH}: {proc.stderr.strip()}")
    lib = ctypes.CDLL(str(lib_path))
    lib.quantize_ple_shard.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.quantize_ple_shard.restype = None
    return lib


def quantize_ple_rows_als(
    lib: ctypes.CDLL,
    rows_f32: np.ndarray,
    *,
    bits: int = 2,
    group_size: int = 64,
    method: str = "als",
    n_iters: int = 6,
    scale_mult: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize `[n_rows, dims]` float32 PLE rows on CPU using `libals_ple_quant.dylib`."""
    arr = np.ascontiguousarray(rows_f32, dtype=np.float32)
    n_rows, dims = arr.shape
    if dims not in (64, 128) or dims % group_size != 0 or (dims * bits) % 32 != 0:
        raise ValueError(f"Unsupported PLE row dims={dims}, bits={bits}, group_size={group_size}")
    words_per_row = (dims * bits) // 32
    groups_per_row = dims // group_size
    w_np = np.empty((n_rows, words_per_row), dtype=np.uint32)
    sc_np = np.empty((n_rows, groups_per_row), dtype=np.uint16)
    bi_np = np.empty((n_rows, groups_per_row), dtype=np.uint16)
    mode_int = 1 if method == "als" else 0
    lib.quantize_ple_shard(
        arr.ctypes.data,
        n_rows,
        dims,
        bits,
        group_size,
        mode_int,
        n_iters,
        ctypes.c_float(scale_mult),
        w_np.ctypes.data,
        sc_np.ctypes.data,
        bi_np.ctypes.data,
    )
    return w_np, sc_np, bi_np


# ---------------------------------------------------------------------------
# Zero-GPU Streaming Safetensors I/O
# ---------------------------------------------------------------------------
def read_safetensors_header(path: Path) -> tuple[int, dict[str, Any]]:
    """Read and validate a safetensors header without touching MLX or GPU memory."""
    with open(path, "rb") as f:
        head = f.read(8)
        if len(head) != 8:
            raise ValueError(f"{path}: truncated safetensors header length")
        n = struct.unpack("<Q", head)[0]
        fsize = os.fstat(f.fileno()).st_size
        if not 0 < n <= min(100 << 20, fsize - 8):
            raise ValueError(f"{path}: invalid safetensors header size {n} (file size {fsize})")
        header = json.loads(f.read(n).decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"{path}: safetensors header is not a JSON object")
    return 8 + n, header


class SafetensorsFile:
    """Random-access zero-GPU reader over a single safetensors file."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.data_offset, self.header = read_safetensors_header(self.path)
        self.metadata: dict[str, str] = dict(self.header.get("__metadata__") or {})
        self._fp = None

    def close(self) -> None:
        if self._fp is not None:
            self._fp.close()
            self._fp = None

    def __enter__(self) -> "SafetensorsFile":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _file(self):
        if self._fp is None:
            self._fp = open(self.path, "rb")
        return self._fp

    def entry(self, key: str) -> dict[str, Any]:
        if key == "__metadata__" or key not in self.header:
            raise KeyError(f"{self.path.name}: missing tensor {key!r}")
        return self.header[key]

    def read_raw_bytes(self, key: str) -> bytes:
        e = self.entry(key)
        b0, b1 = e["data_offsets"]
        fp = self._file()
        fp.seek(self.data_offset + b0)
        buf = fp.read(b1 - b0)
        if len(buf) != b1 - b0:
            raise EOFError(f"{self.path.name}: short read for {key}")
        return buf

    def read_array(self, key: str) -> tuple[str, np.ndarray]:
        e = self.entry(key)
        tag = str(e["dtype"])
        np_dt, itemsize = _DTYPE_INFO[tag]
        shape = tuple(int(x) for x in e["shape"])
        raw = self.read_raw_bytes(key)
        expected = int(np.prod(shape)) * itemsize
        if len(raw) != expected:
            raise ValueError(f"{self.path.name}:{key} byte len {len(raw)} != expected {expected}")
        return tag, np.frombuffer(raw, dtype=np_dt).reshape(shape).copy()

    def read_f32(self, key: str) -> np.ndarray:
        tag, arr = self.read_array(key)
        if tag == "F32":
            return arr
        if tag == "BF16":
            return bf16_u16_to_f32(arr)
        if tag == "F16":
            return arr.astype(np.float32)
        raise ValueError(f"{self.path.name}:{key} has non-float dtype {tag}")

    def memmap_array(self, key: str) -> np.ndarray:
        e = self.entry(key)
        tag = str(e["dtype"])
        np_dt, _ = _DTYPE_INFO[tag]
        shape = tuple(int(x) for x in e["shape"])
        b0 = int(e["data_offsets"][0])
        return np.memmap(self.path, dtype=np_dt, mode="r", offset=self.data_offset + b0, shape=shape)


def _build_safetensors_header(
    specs: list[tuple[str, str, tuple[int, ...]]], metadata: dict[str, str] | None = None
) -> bytes:
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    offset = 0
    for name, tag, shape in specs:
        _, itemsize = _DTYPE_INFO[tag]
        nbytes = int(np.prod(shape)) * itemsize
        header[name] = {
            "dtype": tag,
            "shape": [int(s) for s in shape],
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad
    return header_bytes


def save_safetensors_raw(
    path: Path,
    tensors: dict[str, tuple[str, np.ndarray]],
    *,
    metadata: dict[str, str] | None = None,
    atomic: bool = False,
) -> int:
    """Write safetensors from NumPy arrays with 8-byte aligned headers (zero GPU usage)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    specs: list[tuple[str, str, tuple[int, ...]]] = []
    ordered: list[np.ndarray] = []
    for name, (tag, arr) in tensors.items():
        np_dt, _ = _DTYPE_INFO[tag]
        c_arr = np.ascontiguousarray(arr, dtype=np_dt)
        specs.append((name, tag, tuple(c_arr.shape)))
        ordered.append(c_arr)

    header_bytes = _build_safetensors_header(specs, metadata=metadata)
    dst = path.with_name(f".{path.name}.tmp.{os.getpid()}") if atomic else path
    try:
        with open(dst, "wb") as f:
            f.write(struct.pack("<Q", len(header_bytes)))
            f.write(header_bytes)
            for c_arr in ordered:
                f.write(memoryview(c_arr).cast("B"))
            f.flush()
        if atomic:
            os.replace(dst, path)
    finally:
        if atomic and dst.exists():
            dst.unlink(missing_ok=True)
    return path.stat().st_size


@dataclass
class StreamTensorSpec:
    name: str
    dtype_tag: str
    shape: tuple[int, ...]
    producer: Callable[[], bytes | memoryview | np.ndarray]


def write_safetensors_streaming(
    path: Path,
    specs: list[StreamTensorSpec],
    *,
    metadata: dict[str, str] | None = None,
    atomic: bool = True,
) -> int:
    """Stream-write a multi-GB safetensors file with O(1) tensor peak RAM and atomic rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header_bytes = _build_safetensors_header(
        [(s.name, s.dtype_tag, s.shape) for s in specs],
        metadata=metadata,
    )
    dst = path.with_name(f".{path.name}.tmp.{os.getpid()}") if atomic else path
    try:
        with open(dst, "wb") as f:
            f.write(struct.pack("<Q", len(header_bytes)))
            f.write(header_bytes)
            for spec in specs:
                np_dt, itemsize = _DTYPE_INFO[spec.dtype_tag]
                expected = int(np.prod(spec.shape)) * itemsize
                payload = spec.producer()
                if isinstance(payload, np.ndarray):
                    arr = np.ascontiguousarray(payload, dtype=np_dt)
                    if arr.nbytes != expected:
                        raise ValueError(f"{spec.name}: produced {arr.nbytes} B, expected {expected} B")
                    f.write(memoryview(arr).cast("B"))
                else:
                    mv = memoryview(payload)
                    if len(mv) != expected:
                        raise ValueError(f"{spec.name}: produced {len(mv)} B, expected {expected} B")
                    f.write(mv)
            f.flush()
        if atomic:
            os.replace(dst, path)
    finally:
        if atomic and dst.exists():
            dst.unlink(missing_ok=True)
    return path.stat().st_size


def sha256_file(path: Path, chunk_bytes: int = 16 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_bytes):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# PLE Geometry & Hash Constant Derivation
# ---------------------------------------------------------------------------
def _splitmix64(value: int) -> int:
    value = (value + _GOLDEN) & _MASK64
    value = ((value ^ (value >> 30)) * _MIX1) & _MASK64
    value = ((value ^ (value >> 27)) * _MIX2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for divisor in range(3, math.isqrt(value) + 1, 2):
        if value % divisor == 0:
            return False
    return True


def _nth_prime_after(start: int, count: int) -> int:
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


@dataclass(frozen=True)
class PLEGeometry:
    ple_layer_0: int
    ple_index: int
    vocab_size: int
    ple_embed_dim: int
    ngram_size: int
    heads_per_ngram: int
    heads: int
    dims: int
    ngram_vocab_size_base: int
    ngram_vocab_divisor: int
    split_ngram_parts: int
    seed: int
    head_vocab_sizes: tuple[int, ...]
    head_offsets: tuple[int, ...]
    layer_multipliers: tuple[int, ...]
    total_rows: int
    shard_rows: tuple[int, ...]
    shard_starts: tuple[int, ...]


def derive_ple_geometry(config: dict[str, Any], *, ple_index: int = 0) -> PLEGeometry:
    """Derive exact PLE shard sizes and n-gram hash constants matching TensorFold & mlx_lm."""
    t = dict(config.get("text_config") or config)
    ple_layer_ids = sorted({int(i) for i in t.get("ple_layer_ids") or [2]})
    if not ple_layer_ids:
        raise ValueError("config.json has empty ple_layer_ids")
    ple_layer_0 = ple_layer_ids[ple_index] - 1
    vocab_size = int(t["vocab_size"])
    ple_embed_dim = int(t.get("ple_embed_dim") or t["hidden_size"])
    ngram_size = int(t.get("ngram_size", 3))
    heads_per_ngram = int(t.get("heads_per_ngram", 8))
    heads = (ngram_size - 1) * heads_per_ngram
    dims = ple_embed_dim // heads
    base = int(t.get("ngram_vocab_size_base", 10_000_000))
    divisor = int(t.get("make_ngram_vocab_size_divisible_by", 512))
    n_shards = int(t.get("split_ngram_parts", 128))
    seed = int(t.get("seed") or 1234)

    sizes: list[int] = []
    offsets: list[int] = []
    total = 0
    for head in range(heads):
        sz = _nth_prime_after(base - 1, ple_index * heads + head + 1)
        sizes.append(sz)
        offsets.append(total)
        total += sz

    half = max(1, (((1 << 63) - 1) // max(vocab_size, 1)) // 2)
    mult_base = seed + _PRIME * ple_index
    mults = tuple(
        2 * (_splitmix64((mult_base + _GOLDEN * (i + 1)) & _MASK64) % half) + 1
        for i in range(ngram_size)
    )
    total_rows = math.ceil(total / divisor) * divisor
    base_rows, extra = divmod(total_rows, n_shards)
    shard_rows = tuple(base_rows + (1 if i < extra else 0) for i in range(n_shards))
    shard_starts = [0]
    for cnt in shard_rows:
        shard_starts.append(shard_starts[-1] + cnt)

    return PLEGeometry(
        ple_layer_0=ple_layer_0,
        ple_index=ple_index,
        vocab_size=vocab_size,
        ple_embed_dim=ple_embed_dim,
        ngram_size=ngram_size,
        heads_per_ngram=heads_per_ngram,
        heads=heads,
        dims=dims,
        ngram_vocab_size_base=base,
        ngram_vocab_divisor=divisor,
        split_ngram_parts=n_shards,
        seed=seed,
        head_vocab_sizes=tuple(sizes),
        head_offsets=tuple(offsets),
        layer_multipliers=mults,
        total_rows=total_rows,
        shard_rows=shard_rows,
        shard_starts=tuple(shard_starts),
    )


# ---------------------------------------------------------------------------
# Checkpoint Inspection & Format Detection
# ---------------------------------------------------------------------------
def load_checkpoint_index(model_dir: Path) -> tuple[dict[str, Path], dict[Path, SafetensorsFile]]:
    """Map every tensor name in a checkpoint directory to its shard file and open SafetensorsFile."""
    model_dir = Path(model_dir)
    index_path = model_dir / "model.safetensors.index.json"
    opened: dict[Path, SafetensorsFile] = {}
    tensor_to_file: dict[str, Path] = {}

    if index_path.is_file():
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = idx.get("weight_map") or {}
        for fname in sorted(set(weight_map.values())):
            fpath = model_dir / fname
            if not fpath.is_file():
                raise FileNotFoundError(f"Index references missing shard: {fpath}")
            opened[fpath] = SafetensorsFile(fpath)
        for key, fname in weight_map.items():
            fpath = model_dir / fname
            if key not in opened[fpath].header:
                raise KeyError(f"Tensor {key!r} listed in index but missing from {fname}")
            tensor_to_file[key] = fpath
    else:
        files = sorted(model_dir.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"No .safetensors files found in {model_dir}")
        for fpath in files:
            sf = SafetensorsFile(fpath)
            opened[fpath] = sf
            for key in sf.header:
                if key != "__metadata__":
                    tensor_to_file[key] = fpath

    return tensor_to_file, opened


def detect_checkpoint_format(model_dir: Path, config: dict[str, Any] | None = None, keys: set[str] | None = None) -> str:
    """Detect `tensorfold_mlx`, `mlx_lm_4bit`, or `hf_bf16` checkpoint layout."""
    model_dir = Path(model_dir)
    if config is None:
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if keys is None:
        tensor_to_file, opened = load_checkpoint_index(model_dir)
        try:
            keys = set(tensor_to_file.keys())
        finally:
            for sf in opened.values():
                sf.close()

    quant = config.get("quantization") or config.get("quantization_config") or {}
    is_mlx_quant = (isinstance(quant, dict) and "bits" in quant) or any(k.endswith(".scales") for k in keys)
    has_shard_ple = any(_SHARD_KEY_RE.match(k) for k in keys)
    has_head_ple = any(_HEAD_KEY_RE.match(k) for k in keys)
    has_tf_prefix = any(k.startswith("language_model.") for k in keys)

    if is_mlx_quant:
        if has_tf_prefix or has_shard_ple or config.get("model_type") == "qwen4_exp":
            if not has_head_ple:
                return "tensorfold_mlx"
        return "mlx_lm_4bit"
    return "hf_bf16"


def _resolve_quant_for_path(config: dict[str, Any], *candidate_paths: str) -> tuple[int, int] | None:
    for block_owner in (config, config.get("text_config") or {}):
        for qkey in ("quantization", "quantization_config"):
            q = block_owner.get(qkey)
            if not isinstance(q, dict) or not q:
                continue
            default_bits = int(q.get("bits", 4))
            default_gs = int(q.get("group_size", 64))
            for cand in candidate_paths:
                if cand in q:
                    entry = q[cand]
                    if entry is False or entry == {}:
                        return None
                    if isinstance(entry, dict):
                        return int(entry.get("bits", default_bits)), int(entry.get("group_size", default_gs))
            return default_bits, default_gs
    return None


# ---------------------------------------------------------------------------
# Cache Extraction & Verification
# ---------------------------------------------------------------------------
def verify_ple_cache(
    cache_path: Path,
    *,
    expected_geom: PLEGeometry | None = None,
    verify_sha: bool = False,
) -> dict[str, Any]:
    """Verify integrity, shapes, dtypes, and hash constants of a cached 2-bit ALS PLE file."""
    cache_path = Path(cache_path)
    if not cache_path.is_file():
        raise FileNotFoundError(f"PLE cache does not exist: {cache_path}")

    with SafetensorsFile(cache_path) as sf:
        meta = sf.metadata
        if meta.get("format") != "qwen4_ple_2bit_als_v1":
            raise ValueError(f"{cache_path}: unexpected metadata format {meta.get('format')!r}")
        bits = int(meta.get("bits", 0))
        group_size = int(meta.get("group_size", 0))
        dims = int(meta.get("dims", 0))
        n_shards = int(meta.get("split_ngram_parts", 0))
        if bits != 2 or group_size != 64 or dims <= 0 or n_shards <= 0:
            raise ValueError(f"{cache_path}: invalid PLE cache metadata {meta}")

        for cname in _NGRAM_CONSTANTS:
            if cname not in sf.header:
                raise ValueError(f"{cache_path}: missing PLE constant {cname}")
        _, mults = sf.read_array("layer_multipliers")
        _, sizes = sf.read_array("ngram_heads_vocab_sizes")
        _, offsets = sf.read_array("ngram_heads_offsets")

        words_per_row = (dims * bits) // 32
        groups_per_row = dims // group_size
        total_rows = 0
        shard_rows: list[int] = []
        for sh in range(n_shards):
            wk, sk, bk = f"shard_{sh}.weight", f"shard_{sh}.scales", f"shard_{sh}.biases"
            for k in (wk, sk, bk):
                if k not in sf.header:
                    raise ValueError(f"{cache_path}: missing {k}")
            we, se, be = sf.header[wk], sf.header[sk], sf.header[bk]
            rows = int(we["shape"][0])
            if we["dtype"] != "U32" or tuple(we["shape"]) != (rows, words_per_row):
                raise ValueError(f"{cache_path}: invalid {wk} {we}")
            if se["dtype"] != "BF16" or tuple(se["shape"]) != (rows, groups_per_row):
                raise ValueError(f"{cache_path}: invalid {sk} {se}")
            if be["dtype"] != "BF16" or tuple(be["shape"]) != (rows, groups_per_row):
                raise ValueError(f"{cache_path}: invalid {bk} {be}")
            shard_rows.append(rows)
            total_rows += rows

        if expected_geom is not None:
            if n_shards != expected_geom.split_ngram_parts or dims != expected_geom.dims:
                raise ValueError(
                    f"PLE cache geometry mismatch: cache has shards={n_shards}, dims={dims}; "
                    f"checkpoint expects shards={expected_geom.split_ngram_parts}, dims={expected_geom.dims}"
                )
            if total_rows != expected_geom.total_rows or tuple(shard_rows) != expected_geom.shard_rows:
                raise ValueError(
                    f"PLE cache row mismatch: cache total={total_rows}, expected {expected_geom.total_rows}"
                )
            if not np.array_equal(mults, np.array(expected_geom.layer_multipliers, dtype=np.int64)):
                raise ValueError("PLE cache layer_multipliers mismatch")
            if not np.array_equal(sizes, np.array(expected_geom.head_vocab_sizes, dtype=np.int64)):
                raise ValueError("PLE cache ngram_heads_vocab_sizes mismatch")
            if not np.array_equal(offsets, np.array(expected_geom.head_offsets, dtype=np.int64)):
                raise ValueError("PLE cache ngram_heads_offsets mismatch")

    size_bytes = cache_path.stat().st_size
    out = {
        "cache_path": str(cache_path),
        "format": meta["format"],
        "bits": bits,
        "group_size": group_size,
        "dims": dims,
        "n_shards": n_shards,
        "total_rows": total_rows,
        "shard_rows_sample": shard_rows[0] if len(set(shard_rows)) == 1 else shard_rows,
        "size_bytes": size_bytes,
        "size_gb": round(size_bytes / 1e9, 4),
        "size_gib": round(size_bytes / (1024**3), 4),
        "layer_multipliers": mults.tolist(),
        "head_vocab_sizes_sum": int(sizes.sum()),
    }
    if verify_sha:
        out["sha256"] = sha256_file(cache_path)
    return out


def extract_mtp_cache(
    source_dir: Path,
    mtp_cache_path: Path,
    *,
    force: bool = False,
) -> dict[str, Any] | None:
    """Extract `mtp.*` / `language_model.mtp.*` tensors once into a standalone safetensors cache."""
    source_dir = Path(source_dir)
    mtp_cache_path = Path(mtp_cache_path)

    if mtp_cache_path.is_file() and not force:
        with SafetensorsFile(mtp_cache_path) as sf:
            if sf.metadata.get("format") == "qwen4_mtp_v1":
                sz = mtp_cache_path.stat().st_size
                return {
                    "mtp_cache_path": str(mtp_cache_path),
                    "cached": True,
                    "tensor_count": len([k for k in sf.header if k != "__metadata__"]),
                    "size_bytes": sz,
                    "size_mb": round(sz / 1e6, 2),
                }

    tensor_to_file, opened = load_checkpoint_index(source_dir)
    try:
        mtp_keys = sorted(k for k in tensor_to_file if k.startswith("language_model.mtp.") or k.startswith("mtp."))
        if not mtp_keys:
            return None
        specs: list[StreamTensorSpec] = []
        for k in mtp_keys:
            sf = opened[tensor_to_file[k]]
            entry = sf.entry(k)
            canonical_k = k if k.startswith("language_model.") else f"language_model.{k}"
            specs.append(
                StreamTensorSpec(
                    name=canonical_k,
                    dtype_tag=str(entry["dtype"]),
                    shape=tuple(int(x) for x in entry["shape"]),
                    producer=lambda sf_=sf, k_=k: sf_.read_raw_bytes(k_),
                )
            )
        meta = {
            "format": "qwen4_mtp_v1",
            "source": str(source_dir),
            "tensor_count": str(len(specs)),
        }
        sz = write_safetensors_streaming(mtp_cache_path, specs, metadata=meta, atomic=True)
        return {
            "mtp_cache_path": str(mtp_cache_path),
            "cached": False,
            "tensor_count": len(specs),
            "size_bytes": sz,
            "size_mb": round(sz / 1e6, 2),
        }
    finally:
        for sf in opened.values():
            sf.close()


def _extract_from_shard_source(
    geom: PLEGeometry,
    tensor_to_file: dict[str, Path],
    opened: dict[Path, SafetensorsFile],
    shard_prefix: str,
    config: dict[str, Any],
    cache_path: Path,
    *,
    source_dir: Path,
    als_iters: int,
) -> tuple[int, str]:
    """Extract from a `shard_{0..N-1}` checkpoint (lossless copy if already 2-bit g64, else C ALS)."""
    sh0_key = f"{shard_prefix}.shard_0"
    sh0_sf = opened[tensor_to_file[f"{sh0_key}.weight"]]
    w0_entry = sh0_sf.entry(f"{sh0_key}.weight")
    src_is_quant = f"{sh0_key}.scales" in tensor_to_file

    src_bits: int | None = None
    src_gs: int | None = None
    if src_is_quant:
        q_spec = _resolve_quant_for_path(
            config,
            f"model.layers.{geom.ple_layer_0}.ple.ple_embedding.ngram_embedding.shards.0",
            f"language_model.model.layers.{geom.ple_layer_0}.ple.ple_embedding.ngram_embedding.shards.0",
            f"model.layers.{geom.ple_layer_0}.ple.ple_embedding.ngram_embedding.shard_0",
        )
        if q_spec is not None:
            src_bits, src_gs = q_spec
        else:
            s0_entry = sh0_sf.entry(f"{sh0_key}.scales")
            src_gs = geom.dims // int(s0_entry["shape"][1])
            src_bits = (int(w0_entry["shape"][1]) * 32) // geom.dims

    direct_copy = src_is_quant and src_bits == 2 and src_gs == 64
    lib = None if direct_copy else ensure_quant_lib()

    specs: list[StreamTensorSpec] = []
    for cname, vals in (
        ("layer_multipliers", geom.layer_multipliers),
        ("ngram_heads_vocab_sizes", geom.head_vocab_sizes),
        ("ngram_heads_offsets", geom.head_offsets),
    ):
        arr = np.array(vals, dtype=np.int64)
        specs.append(StreamTensorSpec(cname, "I64", arr.shape, lambda a=arr: a))

    w_cols = (geom.dims * 2) // 32
    g_cols = geom.dims // 64

    if direct_copy:
        for sh in range(geom.split_ngram_parts):
            rows = geom.shard_rows[sh]
            for part, tag, cols in (("weight", "U32", w_cols), ("scales", "BF16", g_cols), ("biases", "BF16", g_cols)):
                src_k = f"{shard_prefix}.shard_{sh}.{part}"
                sf = opened[tensor_to_file[src_k]]
                specs.append(
                    StreamTensorSpec(
                        f"shard_{sh}.{part}",
                        tag,
                        (rows, cols),
                        lambda sf_=sf, k_=src_k: sf_.read_raw_bytes(k_),
                    )
                )
        mode_desc = "lossless_raw_copy_2bit_g64"
    else:
        quant_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

        def _quantize_one_shard(sh_idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            if sh_idx not in quant_cache:
                quant_cache.clear()
                wk = f"{shard_prefix}.shard_{sh_idx}.weight"
                sf_w = opened[tensor_to_file[wk]]
                if src_is_quant:
                    assert src_bits is not None and src_gs is not None
                    _, w_arr = sf_w.read_array(wk)
                    _, sc_arr = opened[tensor_to_file[f"{shard_prefix}.shard_{sh_idx}.scales"]].read_array(
                        f"{shard_prefix}.shard_{sh_idx}.scales"
                    )
                    _, bi_arr = opened[tensor_to_file[f"{shard_prefix}.shard_{sh_idx}.biases"]].read_array(
                        f"{shard_prefix}.shard_{sh_idx}.biases"
                    )
                    f32 = dequantize_affine_cpu_np(w_arr, sc_arr, bi_arr, bits=src_bits, group_size=src_gs)
                else:
                    f32 = sf_w.read_f32(wk)
                quant_cache[sh_idx] = quantize_ple_rows_als(
                    lib, f32, bits=2, group_size=64, method="als", n_iters=als_iters
                )
            return quant_cache[sh_idx]

        for sh in range(geom.split_ngram_parts):
            rows = geom.shard_rows[sh]
            specs.append(StreamTensorSpec(f"shard_{sh}.weight", "U32", (rows, w_cols), lambda s=sh: _quantize_one_shard(s)[0]))
            specs.append(StreamTensorSpec(f"shard_{sh}.scales", "BF16", (rows, g_cols), lambda s=sh: _quantize_one_shard(s)[1]))
            specs.append(StreamTensorSpec(f"shard_{sh}.biases", "BF16", (rows, g_cols), lambda s=sh: _quantize_one_shard(s)[2]))
        mode_desc = f"cpu_als_2bit_g64_from_{'quant' if src_is_quant else 'float'}"

    meta = {
        "format": "qwen4_ple_2bit_als_v1",
        "bits": "2",
        "group_size": "64",
        "method": "als",
        "dims": str(geom.dims),
        "split_ngram_parts": str(geom.split_ngram_parts),
        "total_rows": str(geom.total_rows),
        "ple_layer_0": str(geom.ple_layer_0),
        "source": str(source_dir),
    }
    sz = write_safetensors_streaming(cache_path, specs, metadata=meta, atomic=True)
    return sz, mode_desc


def _extract_from_head_source(
    geom: PLEGeometry,
    tensor_to_file: dict[str, Path],
    opened: dict[Path, SafetensorsFile],
    head_prefix: str,
    config: dict[str, Any],
    cache_path: Path,
    *,
    source_dir: Path,
    als_iters: int,
) -> tuple[int, str]:
    """Extract from per-head `ngram_embedding.{0..H-1}` tables (re-sharding into 128 uniform shards + C ALS)."""
    h0_w = f"{head_prefix}.0.weight"
    h0_sf = opened[tensor_to_file[h0_w]]
    src_is_quant = f"{head_prefix}.0.scales" in tensor_to_file
    w0_entry = h0_sf.entry(h0_w)

    src_bits: int | None = None
    src_gs: int | None = None
    if src_is_quant:
        q_spec = _resolve_quant_for_path(
            config,
            f"model.layers.{geom.ple_layer_0}.ple.ple_embedding.ngram_embedding.0",
        )
        if q_spec is not None:
            src_bits, src_gs = q_spec
        else:
            s0_entry = h0_sf.entry(f"{head_prefix}.0.scales")
            src_gs = geom.dims // int(s0_entry["shape"][1])
            src_bits = (int(w0_entry["shape"][1]) * 32) // geom.dims

    direct_repack = src_is_quant and src_bits == 2 and src_gs == 64
    lib = None if direct_repack else ensure_quant_lib()

    # Open memmaps lazily per head to stream row ranges [start:end] without holding full 160M table in RAM.
    head_maps: list[tuple[np.ndarray, np.ndarray | None, np.ndarray | None]] = []
    for h in range(geom.heads):
        wk = f"{head_prefix}.{h}.weight"
        wm = opened[tensor_to_file[wk]].memmap_array(wk)
        if wm.shape[0] != geom.head_vocab_sizes[h]:
            raise ValueError(f"{wk} rows {wm.shape[0]} != expected {geom.head_vocab_sizes[h]}")
        if src_is_quant:
            sk, bk = f"{head_prefix}.{h}.scales", f"{head_prefix}.{h}.biases"
            sm = opened[tensor_to_file[sk]].memmap_array(sk)
            bm = opened[tensor_to_file[bk]].memmap_array(bk)
            head_maps.append((wm, sm, bm))
        else:
            head_maps.append((wm, None, None))

    w_cols = (geom.dims * 2) // 32
    g_cols = geom.dims // 64
    sum_heads = sum(geom.head_vocab_sizes)
    shard_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def _build_shard(sh_idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if sh_idx in shard_cache:
            return shard_cache[sh_idx]
        shard_cache.clear()
        g_start = geom.shard_starts[sh_idx]
        g_end = geom.shard_starts[sh_idx + 1]
        rows = g_end - g_start

        if direct_repack:
            w_out = np.zeros((rows, w_cols), dtype=np.uint32)
            sc_out = np.zeros((rows, g_cols), dtype=np.uint16)
            bi_out = np.zeros((rows, g_cols), dtype=np.uint16)
            for h, (hoff, hsz) in enumerate(zip(geom.head_offsets, geom.head_vocab_sizes)):
                lo = max(g_start, hoff)
                hi = min(g_end, hoff + hsz)
                if hi <= lo:
                    continue
                wm, sm, bm = head_maps[h]
                assert sm is not None and bm is not None
                w_out[lo - g_start : hi - g_start] = wm[lo - hoff : hi - hoff]
                sc_out[lo - g_start : hi - g_start] = sm[lo - hoff : hi - hoff]
                bi_out[lo - g_start : hi - g_start] = bm[lo - hoff : hi - hoff]
            shard_cache[sh_idx] = (w_out, sc_out, bi_out)
            return shard_cache[sh_idx]

        f32 = np.zeros((rows, geom.dims), dtype=np.float32)
        for h, (hoff, hsz) in enumerate(zip(geom.head_offsets, geom.head_vocab_sizes)):
            lo = max(g_start, hoff)
            hi = min(g_end, hoff + hsz)
            if hi <= lo:
                continue
            wm, sm, bm = head_maps[h]
            sl = slice(lo - hoff, hi - hoff)
            if src_is_quant:
                assert sm is not None and bm is not None and src_bits is not None and src_gs is not None
                part = dequantize_affine_cpu_np(np.asarray(wm[sl]), np.asarray(sm[sl]), np.asarray(bm[sl]), bits=src_bits, group_size=src_gs)
            else:
                tag = str(opened[tensor_to_file[f"{head_prefix}.{h}.weight"]].entry(f"{head_prefix}.{h}.weight")["dtype"])
                raw_sl = np.asarray(wm[sl])
                if tag == "BF16":
                    part = bf16_u16_to_f32(raw_sl)
                elif tag == "F16":
                    part = raw_sl.astype(np.float32)
                else:
                    part = raw_sl.astype(np.float32)
            f32[lo - g_start : hi - g_start] = part
        if g_end > sum_heads:
            f32[max(0, sum_heads - g_start) :] = 0.0
        shard_cache[sh_idx] = quantize_ple_rows_als(lib, f32, bits=2, group_size=64, method="als", n_iters=als_iters)
        return shard_cache[sh_idx]

    specs: list[StreamTensorSpec] = []
    for cname, vals in (
        ("layer_multipliers", geom.layer_multipliers),
        ("ngram_heads_vocab_sizes", geom.head_vocab_sizes),
        ("ngram_heads_offsets", geom.head_offsets),
    ):
        arr = np.array(vals, dtype=np.int64)
        specs.append(StreamTensorSpec(cname, "I64", arr.shape, lambda a=arr: a))
    for sh in range(geom.split_ngram_parts):
        rows = geom.shard_rows[sh]
        specs.append(StreamTensorSpec(f"shard_{sh}.weight", "U32", (rows, w_cols), lambda s=sh: _build_shard(s)[0]))
        specs.append(StreamTensorSpec(f"shard_{sh}.scales", "BF16", (rows, g_cols), lambda s=sh: _build_shard(s)[1]))
        specs.append(StreamTensorSpec(f"shard_{sh}.biases", "BF16", (rows, g_cols), lambda s=sh: _build_shard(s)[2]))

    meta = {
        "format": "qwen4_ple_2bit_als_v1",
        "bits": "2",
        "group_size": "64",
        "method": "als",
        "dims": str(geom.dims),
        "split_ngram_parts": str(geom.split_ngram_parts),
        "total_rows": str(geom.total_rows),
        "ple_layer_0": str(geom.ple_layer_0),
        "source": str(source_dir),
    }
    sz = write_safetensors_streaming(cache_path, specs, metadata=meta, atomic=True)
    mode_desc = "repacked_2bit_g64_from_heads" if direct_repack else f"cpu_als_2bit_g64_from_heads_{'quant' if src_is_quant else 'float'}"
    return sz, mode_desc


def extract_ple_cache(
    source_dir: Path,
    cache_path: Path = DEFAULT_CACHE_PATH,
    *,
    force: bool = False,
    als_iters: int = 6,
    mtp_cache_path: Path | None = None,
) -> dict[str, Any]:
    """Extract and cache the 2-bit ALS PLE table once (idempotent if valid cache already exists)."""
    t0 = time.perf_counter()
    source_dir = Path(source_dir)
    cache_path = Path(cache_path).expanduser()

    config = json.loads((source_dir / "config.json").read_text(encoding="utf-8"))
    geom = derive_ple_geometry(config)

    if cache_path.is_file() and not force:
        info = verify_ple_cache(cache_path, expected_geom=geom)
        info["cached"] = True
        info["elapsed_s"] = round(time.perf_counter() - t0, 3)
        if mtp_cache_path is not None:
            info["mtp"] = extract_mtp_cache(source_dir, Path(mtp_cache_path).expanduser(), force=False)
        return info

    tensor_to_file, opened = load_checkpoint_index(source_dir)
    try:
        shard_prefix: str | None = None
        head_prefix: str | None = None
        for k in tensor_to_file:
            ms = _SHARD_KEY_RE.match(k)
            if ms:
                shard_prefix = k[: k.index(".shard_")]
                break
            mh = _HEAD_KEY_RE.match(k)
            if mh:
                head_prefix = k.rsplit(".", 2)[0]
                break

        if shard_prefix is not None:
            sz, mode_desc = _extract_from_shard_source(
                geom, tensor_to_file, opened, shard_prefix, config, cache_path,
                source_dir=source_dir, als_iters=als_iters,
            )
        elif head_prefix is not None:
            sz, mode_desc = _extract_from_head_source(
                geom, tensor_to_file, opened, head_prefix, config, cache_path,
                source_dir=source_dir, als_iters=als_iters,
            )
        else:
            raise ValueError(f"Could not find PLE n-gram tensors in {source_dir}")
    finally:
        for sf in opened.values():
            sf.close()

    info = verify_ple_cache(cache_path, expected_geom=geom)
    info["cached"] = False
    info["extraction_mode"] = mode_desc
    info["elapsed_s"] = round(time.perf_counter() - t0, 2)
    if mtp_cache_path is not None:
        info["mtp"] = extract_mtp_cache(source_dir, Path(mtp_cache_path).expanduser(), force=force)
    return info


# ---------------------------------------------------------------------------
# Config & Support File Builders
# ---------------------------------------------------------------------------
def _ordered_eos_list(config: dict[str, Any]) -> list[int]:
    t = dict(config.get("text_config") or config)
    raw_t = t.get("eos_token_id")
    raw_top = config.get("eos_token_id")
    vals: list[int] = []
    for src in (raw_t, raw_top):
        if isinstance(src, list):
            for x in src:
                if x is not None and int(x) not in vals:
                    vals.append(int(x))
        elif src is not None and int(src) not in vals:
            vals.append(int(src))
    return vals


def build_tensorfold_config(
    src_config: dict[str, Any],
    geom: PLEGeometry,
    *,
    backbone_bits: int = 4,
    backbone_group_size: int = 32,
    keep_bf16_backbone: bool = False,
    force_override_group_size: int | None = None,
) -> dict[str, Any]:
    """Build a flat `qwen4_exp` config.json with 2-bit g64 PLE shard overrides."""
    t = dict(src_config.get("text_config") or src_config)
    num_layers = int(t["num_hidden_layers"])
    layer_types = list(t.get("layer_types") or [])
    if not layer_types:
        k = int(t.get("full_attention_interval", 4))
        layer_types = ["full_attention" if (i + 1) % k == 0 else "linear_attention" for i in range(num_layers)]
    else:
        layer_types = layer_types[:num_layers]

    rope = dict(t.get("rope_parameters") or {})
    head_dim = int(t.get("head_dim") or int(t["hidden_size"]) // int(t["num_attention_heads"]))
    partial = float(rope.get("partial_rotary_factor", t.get("partial_rotary_factor", 0.25)))
    eos_list = _ordered_eos_list(src_config)
    pad_id = t.get("pad_token_id")
    if pad_id is None:
        pad_id = eos_list[0] if eos_list else 0

    quant_block: dict[str, Any] = {
        "group_size": backbone_group_size,
        "bits": backbone_bits,
        "mode": "affine",
    }
    # Preserve non-PLE per-module overrides (e.g. lm_head or embed_tokens) if present in source
    for owner in (src_config, t):
        src_q = owner.get("quantization") or owner.get("quantization_config")
        if isinstance(src_q, dict):
            for k, v in src_q.items():
                if k in ("group_size", "bits", "mode", "quant_method"):
                    continue
                if "ngram_embedding" in k:
                    continue
                if isinstance(v, dict) and "bits" in v:
                    gs = force_override_group_size if force_override_group_size is not None else int(
                        v.get("group_size", backbone_group_size)
                    )
                    quant_block[k] = {
                        "bits": int(v["bits"]),
                        "group_size": gs,
                        "mode": str(v.get("mode", "affine")),
                    }
            break

    override_spec = {"bits": 2, "group_size": 64, "mode": "affine"}
    for sh in range(geom.split_ngram_parts):
        quant_block[f"model.layers.{geom.ple_layer_0}.ple.ple_embedding.ngram_embedding.shards.{sh}"] = dict(
            override_spec
        )

    out_cfg: dict[str, Any] = {
        "model_type": "qwen4_exp",
        "architectures": ["Qwen4ExpForCausalLM"],
        "hidden_size": int(t["hidden_size"]),
        "num_hidden_layers": num_layers,
        "layer_types": layer_types,
        "vocab_size": int(t["vocab_size"]),
        "max_position_embeddings": int(t.get("max_position_embeddings", 1048576)),
        "rms_norm_eps": float(t.get("rms_norm_eps", 1e-6)),
        "num_attention_heads": int(t["num_attention_heads"]),
        "num_key_value_heads": int(t["num_key_value_heads"]),
        "head_dim": head_dim,
        "rope_parameters": {
            "rope_theta": float(rope.get("rope_theta", t.get("rope_theta", 10_000_000.0))),
            "partial_rotary_factor": partial,
        },
        "linear_num_key_heads": int(t["linear_num_key_heads"]),
        "linear_num_value_heads": int(t["linear_num_value_heads"]),
        "linear_key_head_dim": int(t["linear_key_head_dim"]),
        "linear_value_head_dim": int(t["linear_value_head_dim"]),
        "linear_conv_kernel_dim": int(t["linear_conv_kernel_dim"]),
        "output_gate_type": str(t.get("output_gate_type") or "sigmoid"),
        "num_experts": int(t["num_experts"]),
        "num_experts_per_tok": int(t["num_experts_per_tok"]),
        "moe_intermediate_size": int(t["moe_intermediate_size"]),
        "shared_expert_intermediate_size": int(t["shared_expert_intermediate_size"]),
        "hc_count": int(t.get("hc_count", 4)),
        "hc_lowrank": int(t.get("hc_lowrank", 256)),
        "indexer_n_heads": int(t.get("indexer_n_heads", 4)),
        "indexer_head_dim": int(t.get("indexer_head_dim", 128)),
        "indexer_budget": int(t.get("indexer_budget", 2048)),
        "indexer_compress_ratio": int(t.get("indexer_compress_ratio", 4)),
        "ple_layer_ids": [int(i) for i in t["ple_layer_ids"]],
        "ple_embed_dim": geom.ple_embed_dim,
        "ple_conv_kernel_size": int(t.get("ple_conv_kernel_size", 4)),
        "ngram_size": geom.ngram_size,
        "heads_per_ngram": geom.heads_per_ngram,
        "ngram_vocab_size_base": geom.ngram_vocab_size_base,
        "make_ngram_vocab_size_divisible_by": geom.ngram_vocab_divisor,
        "split_ngram_parts": geom.split_ngram_parts,
        "seed": geom.seed,
        "eos_token_id": eos_list,
        "pad_token_id": int(pad_id),
        "tie_word_embeddings": bool(t.get("tie_word_embeddings", False)),
        "torch_dtype": "bfloat16",
    }
    if not keep_bf16_backbone:
        out_cfg["quantization"] = quant_block
        out_cfg["quantization_config"] = json.loads(json.dumps(quant_block))
    else:
        bf16_quant = {
            "group_size": 64,
            "bits": 2,
            "mode": "affine",
        }
        # Mark only PLE shards as quantized in config; backbone tensors omit .scales so TensorFold keeps them BF16.
        out_cfg["quantization"] = {**bf16_quant, **{k: v for k, v in quant_block.items() if "ngram_embedding" in k}}
        out_cfg["quantization_config"] = json.loads(json.dumps(out_cfg["quantization"]))
    return out_cfg


def build_mlx_lm_config(src_config: dict[str, Any], geom: PLEGeometry) -> dict[str, Any]:
    """Update an `mlx_lm` config.json with 2-bit g64 per-head PLE overrides."""
    cfg = json.loads(json.dumps(src_config))
    base_q = dict(cfg.get("quantization") or cfg.get("quantization_config") or {"group_size": 64, "bits": 4, "mode": "affine"})
    cleaned_q = {
        k: v
        for k, v in base_q.items()
        if "ngram_embedding" not in k
    }
    override_spec = {"bits": 2, "group_size": 64, "mode": "affine"}
    for h in range(geom.heads):
        cleaned_q[f"model.layers.{geom.ple_layer_0}.ple.ple_embedding.ngram_embedding.{h}"] = dict(override_spec)
    cfg["quantization"] = cleaned_q
    cfg["quantization_config"] = json.loads(json.dumps(cleaned_q))
    if "text_config" in cfg and isinstance(cfg["text_config"], dict):
        cfg["text_config"].setdefault("seed", geom.seed)
    else:
        cfg.setdefault("seed", geom.seed)
    return cfg


def _copy_support_files(input_dir: Path, out_dir: Path, *, symlink: bool = False) -> list[str]:
    copied: list[str] = []
    for fname in _COPY_SUPPORT_FILES:
        src = input_dir / fname
        if not src.exists():
            continue
        dst = out_dir / fname
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        if symlink:
            dst.symlink_to(src.resolve())
        else:
            shutil.copy2(src, dst)
        copied.append(fname)
    return copied


# ---------------------------------------------------------------------------
# Cache -> Shard / Head Streaming Helpers
# ---------------------------------------------------------------------------
def _make_ple_shard_specs_from_cache(
    cache_sf: SafetensorsFile,
    geom: PLEGeometry,
    sh_indices: list[int],
    *,
    prefix: str,
) -> list[StreamTensorSpec]:
    specs: list[StreamTensorSpec] = []
    for sh in sh_indices:
        for part in ("weight", "scales", "biases"):
            ck = f"shard_{sh}.{part}"
            e = cache_sf.entry(ck)
            specs.append(
                StreamTensorSpec(
                    name=f"{prefix}.shard_{sh}.{part}",
                    dtype_tag=str(e["dtype"]),
                    shape=tuple(int(x) for x in e["shape"]),
                    producer=lambda ck_=ck: cache_sf.read_raw_bytes(ck_),
                )
            )
    return specs


def _make_ple_head_specs_from_cache(
    cache_sf: SafetensorsFile,
    geom: PLEGeometry,
    head_indices: list[int],
    *,
    prefix: str,
) -> list[StreamTensorSpec]:
    """Slice contiguous 2-bit ALS cache shards into per-head `[head_vocab_sizes[h], ...]` tables."""
    # Memmap cache shards once (zero RAM copy)
    w_maps = [cache_sf.memmap_array(f"shard_{s}.weight") for s in range(geom.split_ngram_parts)]
    s_maps = [cache_sf.memmap_array(f"shard_{s}.scales") for s in range(geom.split_ngram_parts)]
    b_maps = [cache_sf.memmap_array(f"shard_{s}.biases") for s in range(geom.split_ngram_parts)]

    def _slice_head_part(h_idx: int, part: str) -> np.ndarray:
        start = geom.head_offsets[h_idx]
        size = geom.head_vocab_sizes[h_idx]
        end = start + size
        maps = w_maps if part == "weight" else s_maps if part == "scales" else b_maps
        pieces: list[np.ndarray] = []
        for sh in range(geom.split_ngram_parts):
            s0, s1 = geom.shard_starts[sh], geom.shard_starts[sh + 1]
            lo, hi = max(start, s0), min(end, s1)
            if hi > lo:
                pieces.append(np.asarray(maps[sh][lo - s0 : hi - s0]))
        return pieces[0].copy() if len(pieces) == 1 else np.concatenate(pieces, axis=0)

    specs: list[StreamTensorSpec] = []
    w_cols = int(w_maps[0].shape[1])
    g_cols = int(s_maps[0].shape[1])
    for h in head_indices:
        sz = geom.head_vocab_sizes[h]
        specs.append(StreamTensorSpec(f"{prefix}.{h}.weight", "U32", (sz, w_cols), lambda h_=h: _slice_head_part(h_, "weight")))
        specs.append(StreamTensorSpec(f"{prefix}.{h}.scales", "BF16", (sz, g_cols), lambda h_=h: _slice_head_part(h_, "scales")))
        specs.append(StreamTensorSpec(f"{prefix}.{h}.biases", "BF16", (sz, g_cols), lambda h_=h: _slice_head_part(h_, "biases")))
    return specs


# ---------------------------------------------------------------------------
# Splice Pipelines
# ---------------------------------------------------------------------------
def _partition_layers(num_layers: int, max_files: int = 8) -> list[list[int]]:
    n_files = min(max_files, max(1, num_layers))
    base, extra = divmod(num_layers, n_files)
    groups: list[list[int]] = []
    cur = 0
    for i in range(n_files):
        cnt = base + (1 if i < extra else 0)
        groups.append(list(range(cur, cur + cnt)))
        cur += cnt
    return groups


def _partition_items(items: list[int], max_files: int = 8) -> list[list[int]]:
    n_files = min(max_files, max(1, len(items)))
    base, extra = divmod(len(items), n_files)
    groups: list[list[int]] = []
    cur = 0
    for i in range(n_files):
        cnt = base + (1 if i < extra else 0)
        groups.append(items[cur : cur + cnt])
        cur += cnt
    return groups


def _detect_norms_around_one(
    tensor_to_file: dict[str, Path],
    opened: dict[Path, SafetensorsFile],
) -> bool:
    means: list[float] = []
    for k, fpath in tensor_to_file.items():
        if k.endswith(".attn_hyper_connection.hc_norm.weight") and ".mtp." not in k:
            arr = opened[fpath].read_f32(k)
            means.append(float(arr.mean()))
            if len(means) >= 8:
                break
    if not means:
        return False
    med = float(np.median(means))
    return med > 0.4


def _splice_tensorfold_to_tensorfold(
    input_dir: Path,
    out_dir: Path,
    cache_sf: SafetensorsFile,
    src_config: dict[str, Any],
    geom: PLEGeometry,
    *,
    mtp_cache_sf: SafetensorsFile | None,
    link_unchanged: bool,
) -> tuple[dict[str, str], int, dict[str, Any]]:
    tensor_to_file, opened = load_checkpoint_index(input_dir)
    try:
        ple_prefix = f"language_model.model.layers.{geom.ple_layer_0}.ple.ple_embedding.ngram_embedding"
        ple_file_set = {tensor_to_file[k] for k in tensor_to_file if _SHARD_KEY_RE.match(k)}
        non_ple_files = sorted({p for p in opened if p not in ple_file_set}, key=lambda p: p.name)
        mixed_ple_files = [
            p for p in sorted(ple_file_set, key=lambda p: p.name)
            if any(not _SHARD_KEY_RE.match(k) and k != "__metadata__" for k in opened[p].header)
        ]

        ple_groups = _partition_items(list(range(geom.split_ngram_parts)), max_files=8)
        has_mtp_in_src = any(".mtp." in k or k.startswith("mtp.") for k in tensor_to_file)
        need_extra_mtp = (not has_mtp_in_src) and (mtp_cache_sf is not None)
        need_ple_consts = not any(k.endswith(".layer_multipliers") for k in tensor_to_file)

        n_backbone_files = len(non_ple_files) + len(mixed_ple_files) + (1 if need_extra_mtp else 0)
        total_out_files = n_backbone_files + len(ple_groups)
        weight_map: dict[str, str] = {}
        total_bytes = 0
        out_idx = 1

        # 1. Preserve pure non-PLE backbone shards unchanged (copy or symlink), injecting PLE constants into shard 1 if absent.
        for fpath in non_ple_files:
            fname = f"model-{out_idx:05d}-of-{total_out_files:05d}.safetensors"
            dst = out_dir / fname
            sf = opened[fpath]
            keys = [k for k in sf.header if k != "__metadata__"]

            inject_consts = out_idx == 1 and need_ple_consts
            if not inject_consts:
                if link_unchanged and fpath.name == fname:
                    dst.symlink_to(fpath.resolve())
                elif link_unchanged:
                    dst.symlink_to(fpath.resolve())
                else:
                    shutil.copy2(fpath, dst)
                sz = dst.stat().st_size
            else:
                specs = [
                    StreamTensorSpec(
                        k,
                        str(sf.entry(k)["dtype"]),
                        tuple(int(x) for x in sf.entry(k)["shape"]),
                        lambda sf_=sf, k_=k: sf_.read_raw_bytes(k_),
                    )
                    for k in keys
                ]
                for cname in _NGRAM_CONSTANTS:
                    e = cache_sf.entry(cname)
                    specs.append(
                        StreamTensorSpec(
                            f"{ple_prefix.rsplit('.', 1)[0]}.{cname}",
                            str(e["dtype"]),
                            tuple(int(x) for x in e["shape"]),
                            lambda c_=cname: cache_sf.read_raw_bytes(c_),
                        )
                    )
                sz = write_safetensors_streaming(dst, specs, metadata={"format": "mlx"}, atomic=True)
                keys = [s.name for s in specs]

            for k in keys:
                weight_map[k] = fname
            total_bytes += sz
            out_idx += 1

        # 2. If any input shard mixed PLE and non-PLE keys, strip PLE keys and rewrite cleanly.
        for fpath in mixed_ple_files:
            fname = f"model-{out_idx:05d}-of-{total_out_files:05d}.safetensors"
            sf = opened[fpath]
            specs = []
            for k in sf.header:
                if k == "__metadata__" or _SHARD_KEY_RE.match(k):
                    continue
                e = sf.entry(k)
                specs.append(
                    StreamTensorSpec(
                        k,
                        str(e["dtype"]),
                        tuple(int(x) for x in e["shape"]),
                        lambda sf_=sf, k_=k: sf_.read_raw_bytes(k_),
                    )
                )
            if out_idx == 1 and need_ple_consts:
                for cname in _NGRAM_CONSTANTS:
                    e = cache_sf.entry(cname)
                    specs.append(
                        StreamTensorSpec(
                            f"{ple_prefix.rsplit('.', 1)[0]}.{cname}",
                            str(e["dtype"]),
                            tuple(int(x) for x in e["shape"]),
                            lambda c_=cname: cache_sf.read_raw_bytes(c_),
                        )
                    )
            sz = write_safetensors_streaming(out_dir / fname, specs, metadata={"format": "mlx"}, atomic=True)
            for s in specs:
                weight_map[s.name] = fname
            total_bytes += sz
            out_idx += 1

        # 3. Optional MTP splice if input lacked MTP
        if need_extra_mtp and mtp_cache_sf is not None:
            fname = f"model-{out_idx:05d}-of-{total_out_files:05d}.safetensors"
            specs = [
                StreamTensorSpec(
                    k,
                    str(mtp_cache_sf.entry(k)["dtype"]),
                    tuple(int(x) for x in mtp_cache_sf.entry(k)["shape"]),
                    lambda k_=k: mtp_cache_sf.read_raw_bytes(k_),
                )
                for k in mtp_cache_sf.header
                if k != "__metadata__"
            ]
            sz = write_safetensors_streaming(out_dir / fname, specs, metadata={"format": "mlx"}, atomic=True)
            for s in specs:
                weight_map[s.name] = fname
            total_bytes += sz
            out_idx += 1

        # 4. Write cached 2-bit ALS PLE shards
        ple_bytes = 0
        for sh_group in ple_groups:
            fname = f"model-{out_idx:05d}-of-{total_out_files:05d}.safetensors"
            specs = _make_ple_shard_specs_from_cache(cache_sf, geom, sh_group, prefix=ple_prefix)
            sz = write_safetensors_streaming(out_dir / fname, specs, metadata={"format": "mlx"}, atomic=True)
            for s in specs:
                weight_map[s.name] = fname
            ple_bytes += sz
            total_bytes += sz
            out_idx += 1

        # Preserve backbone bits/group_size from input config
        q_spec = _resolve_quant_for_path(src_config, "") or (4, 32)
        out_cfg = build_tensorfold_config(
            src_config, geom, backbone_bits=q_spec[0], backbone_group_size=q_spec[1], keep_bf16_backbone=False
        )
        (out_dir / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")
        return weight_map, total_bytes, {
            "pipeline": "tensorfold_mlx -> tensorfold",
            "ple_bytes": ple_bytes,
            "mtp_spliced": need_extra_mtp,
            "backbone_bits": q_spec[0],
            "backbone_group_size": q_spec[1],
        }
    finally:
        for sf in opened.values():
            sf.close()


def _splice_mlx_lm_to_mlx_lm(
    input_dir: Path,
    out_dir: Path,
    cache_sf: SafetensorsFile,
    src_config: dict[str, Any],
    geom: PLEGeometry,
    *,
    link_unchanged: bool,
) -> tuple[dict[str, str], int, dict[str, Any]]:
    tensor_to_file, opened = load_checkpoint_index(input_dir)
    try:
        ple_head_prefix = f"model.layers.{geom.ple_layer_0}.ple.ple_embedding.ngram_embedding"
        ple_file_set = {tensor_to_file[k] for k in tensor_to_file if _HEAD_KEY_RE.match(k)}
        pure_backbone_files = sorted({p for p in opened if p not in ple_file_set}, key=lambda p: p.name)
        mixed_files = [
            p for p in sorted(ple_file_set, key=lambda p: p.name)
            if any(not _HEAD_KEY_RE.match(k) and k != "__metadata__" for k in opened[p].header)
        ]

        head_groups = _partition_items(list(range(geom.heads)), max_files=min(4, geom.heads))
        total_out_files = len(pure_backbone_files) + len(mixed_files) + len(head_groups)
        weight_map: dict[str, str] = {}
        total_bytes = 0
        out_idx = 1

        for fpath in pure_backbone_files:
            fname = f"model-{out_idx:05d}-of-{total_out_files:05d}.safetensors"
            dst = out_dir / fname
            if link_unchanged:
                dst.symlink_to(fpath.resolve())
            else:
                shutil.copy2(fpath, dst)
            for k in opened[fpath].header:
                if k != "__metadata__":
                    weight_map[k] = fname
            total_bytes += dst.stat().st_size
            out_idx += 1

        for fpath in mixed_files:
            fname = f"model-{out_idx:05d}-of-{total_out_files:05d}.safetensors"
            sf = opened[fpath]
            specs = []
            for k in sf.header:
                if k == "__metadata__" or _HEAD_KEY_RE.match(k):
                    continue
                e = sf.entry(k)
                specs.append(
                    StreamTensorSpec(
                        k,
                        str(e["dtype"]),
                        tuple(int(x) for x in e["shape"]),
                        lambda sf_=sf, k_=k: sf_.read_raw_bytes(k_),
                    )
                )
            sz = write_safetensors_streaming(out_dir / fname, specs, metadata={"format": "mlx"}, atomic=True)
            for s in specs:
                weight_map[s.name] = fname
            total_bytes += sz
            out_idx += 1

        ple_bytes = 0
        for h_group in head_groups:
            fname = f"model-{out_idx:05d}-of-{total_out_files:05d}.safetensors"
            specs = _make_ple_head_specs_from_cache(cache_sf, geom, h_group, prefix=ple_head_prefix)
            sz = write_safetensors_streaming(out_dir / fname, specs, metadata={"format": "mlx"}, atomic=True)
            for s in specs:
                weight_map[s.name] = fname
            ple_bytes += sz
            total_bytes += sz
            out_idx += 1

        out_cfg = build_mlx_lm_config(src_config, geom)
        (out_dir / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")
        return weight_map, total_bytes, {
            "pipeline": "mlx_lm_4bit -> mlx_lm",
            "ple_bytes": ple_bytes,
            "mtp_spliced": False,
        }
    finally:
        for sf in opened.values():
            sf.close()


def _transform_mlx_lm_tensor_to_tensorfold(
    key: str,
    sf: SafetensorsFile,
    tensor_to_file: dict[str, Path],
    opened: dict[Path, SafetensorsFile],
    *,
    around_one: bool,
    hc_lowrank: int,
    hc_count: int,
    src_bits: int,
    src_gs: int,
    dst_gs: int,
) -> list[tuple[str, str, np.ndarray]]:
    """Transform one `mlx_lm_4bit` backbone tensor into TensorFold `qwen4_exp` format."""
    # Strip prefixes cleanly
    if key.startswith("model.language_model."):
        rel = "model." + key[len("model.language_model.") :]
    elif key.startswith("language_model."):
        rel = key[len("language_model.") :]
    else:
        rel = key

    out_k = f"language_model.{rel}"
    tag, arr = sf.read_array(key)

    # 1. Dequantize shared_expert_gate to BF16 [1, D]
    if rel.endswith(".mlp.shared_expert_gate.scales") or rel.endswith(".mlp.shared_expert_gate.biases"):
        return []
    if rel.endswith(".mlp.shared_expert_gate.weight"):
        scales_k = key[:-7] + ".scales"
        if scales_k in tensor_to_file:
            biases_k = key[:-7] + ".biases"
            _, sc_arr = opened[tensor_to_file[scales_k]].read_array(scales_k)
            _, bi_arr = opened[tensor_to_file[biases_k]].read_array(biases_k)
            f32 = dequantize_affine_cpu_np(arr, sc_arr, bi_arr, bits=src_bits, group_size=src_gs)
            return [(out_k, "BF16", f32_to_bf16_u16(f32))]
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return [(out_k, "BF16", f32_to_bf16_u16(arr) if tag == "F32" else arr)]

    # 2. CenteredRMSNorm weights -> F32 around_zero (w - 1.0 if around_one)
    if any(out_k.endswith(sfx) for sfx in _CENTERED_NORM_SUFFIXES):
        f32 = bf16_u16_to_f32(arr) if tag == "BF16" else arr.astype(np.float32)
        if around_one:
            f32 = f32 - np.float32(1.0)
        return [(out_k, "F32", f32)]

    # 3. GatedDeltaNet scalar parameters -> F32
    if rel.endswith((".linear_attn.A_log", ".linear_attn.dt_bias")):
        f32 = bf16_u16_to_f32(arr) if tag == "BF16" else arr.astype(np.float32)
        return [(out_k, "F32", f32)]

    # 4. Split merged hyper_connection down+inject [hc_lowrank + hc_count, ...] -> separate tensors
    is_hc_down = ".attn_hyper_connection.input_mix_weight_down." in out_k or ".mlp_hyper_connection.input_mix_weight_down." in out_k
    if is_hc_down and arr.shape[0] == hc_lowrank + hc_count:
        if (out_k.endswith((".scales", ".biases"))) and dst_gs != src_gs:
            if src_gs % dst_gs != 0:
                raise ValueError(f"Cannot widen group_size {src_gs} -> {dst_gs} for {out_k}")
            arr = np.repeat(arr, src_gs // dst_gs, axis=-1)
        down_arr = arr[:hc_lowrank].copy()
        inj_arr = arr[hc_lowrank : hc_lowrank + hc_count].copy()
        inj_k = out_k.replace(".input_mix_weight_down.", ".block_inject_weight.")
        return [(out_k, tag, down_arr), (inj_k, tag, inj_arr)]

    # 5. Lossless g64 -> g32 scale/bias widening for quantized tensors
    if out_k.endswith((".scales", ".biases")) and dst_gs != src_gs:
        if src_gs % dst_gs != 0:
            raise ValueError(f"Cannot widen group_size {src_gs} -> {dst_gs} for {out_k}")
        arr = np.repeat(arr, src_gs // dst_gs, axis=-1)

    return [(out_k, tag, arr)]


def _splice_mlx_lm_to_tensorfold(
    input_dir: Path,
    out_dir: Path,
    cache_sf: SafetensorsFile,
    src_config: dict[str, Any],
    geom: PLEGeometry,
    *,
    mtp_cache_sf: SafetensorsFile | None,
    backbone_group_size: int,
) -> tuple[dict[str, str], int, dict[str, Any]]:
    tensor_to_file, opened = load_checkpoint_index(input_dir)
    try:
        t = dict(src_config.get("text_config") or src_config)
        num_layers = int(t["num_hidden_layers"])
        hc_lowrank = int(t.get("hc_lowrank", 256))
        hc_count = int(t.get("hc_count", 4))
        q_spec = _resolve_quant_for_path(src_config, "") or (4, 64)
        src_bits, src_gs = q_spec
        around_one = _detect_norms_around_one(tensor_to_file, opened)

        layer_groups = _partition_layers(num_layers, max_files=8)
        ple_groups = _partition_items(list(range(geom.split_ngram_parts)), max_files=8)
        total_out_files = len(layer_groups) + 1 + len(ple_groups)
        ple_prefix = f"language_model.model.layers.{geom.ple_layer_0}.ple.ple_embedding.ngram_embedding"
        ple_const_prefix = f"language_model.model.layers.{geom.ple_layer_0}.ple.ple_embedding"

        # Group non-PLE keys by layer vs non-layer
        layer_keys: dict[int, list[str]] = {i: [] for i in range(num_layers)}
        non_layer_keys: list[str] = []
        mtp_keys_in_src: list[str] = []
        for k in sorted(tensor_to_file):
            if _HEAD_KEY_RE.match(k) or _SHARD_KEY_RE.match(k):
                continue
            if k.startswith(("model.visual.", "visual.", "vision_tower.")):
                continue
            if k.endswith(_NGRAM_CONSTANTS):
                continue
            if k.startswith(("mtp.", "model.mtp.", "language_model.mtp.")):
                mtp_keys_in_src.append(k)
                continue
            m = _LAYER_IDX_RE.search(k)
            if m:
                layer_keys[int(m.group(1))].append(k)
            else:
                non_layer_keys.append(k)

        weight_map: dict[str, str] = {}
        total_bytes = 0
        out_idx = 1

        # 1. Decoder layers (shards 1..len(layer_groups))
        for grp in layer_groups:
            fname = f"model-{out_idx:05d}-of-{total_out_files:05d}.safetensors"
            tensors: dict[str, tuple[str, np.ndarray]] = {}
            for lidx in grp:
                for k in layer_keys[lidx]:
                    for out_k, out_tag, out_arr in _transform_mlx_lm_tensor_to_tensorfold(
                        k,
                        opened[tensor_to_file[k]],
                        tensor_to_file,
                        opened,
                        around_one=around_one,
                        hc_lowrank=hc_lowrank,
                        hc_count=hc_count,
                        src_bits=src_bits,
                        src_gs=src_gs,
                        dst_gs=backbone_group_size,
                    ):
                        tensors[out_k] = (out_tag, out_arr)
                if lidx == geom.ple_layer_0:
                    for cname in _NGRAM_CONSTANTS:
                        _, carr = cache_sf.read_array(cname)
                        tensors[f"{ple_const_prefix}.{cname}"] = ("I64", carr)
            sz = save_safetensors_raw(out_dir / fname, tensors, metadata={"format": "mlx"}, atomic=True)
            for k in tensors:
                weight_map[k] = fname
            total_bytes += sz
            del tensors
            out_idx += 1

        # 2. Non-layer weights + optional MTP
        fname = f"model-{out_idx:05d}-of-{total_out_files:05d}.safetensors"
        tensors = {}
        for k in non_layer_keys:
            for out_k, out_tag, out_arr in _transform_mlx_lm_tensor_to_tensorfold(
                k,
                opened[tensor_to_file[k]],
                tensor_to_file,
                opened,
                around_one=around_one,
                hc_lowrank=hc_lowrank,
                hc_count=hc_count,
                src_bits=src_bits,
                src_gs=src_gs,
                dst_gs=backbone_group_size,
            ):
                tensors[out_k] = (out_tag, out_arr)

        mtp_spliced = False
        if mtp_keys_in_src:
            for k in mtp_keys_in_src:
                for out_k, out_tag, out_arr in _transform_mlx_lm_tensor_to_tensorfold(
                    k,
                    opened[tensor_to_file[k]],
                    tensor_to_file,
                    opened,
                    around_one=around_one,
                    hc_lowrank=hc_lowrank,
                    hc_count=hc_count,
                    src_bits=src_bits,
                    src_gs=src_gs,
                    dst_gs=backbone_group_size,
                ):
                    tensors[out_k] = (out_tag, out_arr)
        elif mtp_cache_sf is not None:
            for k in mtp_cache_sf.header:
                if k == "__metadata__":
                    continue
                tag, arr = mtp_cache_sf.read_array(k)
                if k.endswith((".scales", ".biases")) and backbone_group_size != 32:
                    # MTP cache is 4b-g32; warn/raise if caller explicitly requests incompatible group size
                    raise ValueError(
                        f"MTP cache {mtp_cache_sf.path} uses group_size=32; pass --backbone-group-size 32 or --no-mtp"
                    )
                tensors[k] = (tag, arr)
            mtp_spliced = True

        sz = save_safetensors_raw(out_dir / fname, tensors, metadata={"format": "mlx"}, atomic=True)
        for k in tensors:
            weight_map[k] = fname
        total_bytes += sz
        del tensors
        out_idx += 1

        # 3. Cached 2-bit ALS PLE shards
        ple_bytes = 0
        for sh_group in ple_groups:
            fname = f"model-{out_idx:05d}-of-{total_out_files:05d}.safetensors"
            specs = _make_ple_shard_specs_from_cache(cache_sf, geom, sh_group, prefix=ple_prefix)
            sz = write_safetensors_streaming(out_dir / fname, specs, metadata={"format": "mlx"}, atomic=True)
            for s in specs:
                weight_map[s.name] = fname
            ple_bytes += sz
            total_bytes += sz
            out_idx += 1

        out_cfg = build_tensorfold_config(
            src_config,
            geom,
            backbone_bits=src_bits,
            backbone_group_size=backbone_group_size,
            keep_bf16_backbone=False,
            force_override_group_size=backbone_group_size,
        )
        (out_dir / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")
        return weight_map, total_bytes, {
            "pipeline": "mlx_lm_4bit -> tensorfold",
            "ple_bytes": ple_bytes,
            "mtp_spliced": mtp_spliced,
            "widened_g64_to_g32": (src_gs == 64 and backbone_group_size == 32),
            "around_one_converted_to_zero": around_one,
            "backbone_bits": src_bits,
            "backbone_group_size": backbone_group_size,
        }
    finally:
        for sf in opened.values():
            sf.close()


def _is_quantized_linear_rel(rel: str) -> bool:
    """Return True if a normalized `model.*` / `lm_head.*` tensor is quantized in MLX checkpoints."""
    if rel in ("model.embed_tokens.weight", "lm_head.weight"):
        return True
    if any(
        rel.endswith(sfx)
        for sfx in (
            ".self_attn.q_proj.weight",
            ".self_attn.k_proj.weight",
            ".self_attn.v_proj.weight",
            ".self_attn.o_proj.weight",
            ".self_attn.indexer.index_qk_proj.weight",
            ".linear_attn.in_proj_qkv.weight",
            ".linear_attn.in_proj_z.weight",
            ".linear_attn.in_proj_b.weight",
            ".linear_attn.in_proj_a.weight",
            ".linear_attn.out_proj.weight",
            ".mlp.switch_mlp.gate_proj.weight",
            ".mlp.switch_mlp.up_proj.weight",
            ".mlp.switch_mlp.down_proj.weight",
            ".mlp.shared_expert.gate_proj.weight",
            ".mlp.shared_expert.up_proj.weight",
            ".mlp.shared_expert.down_proj.weight",
            ".input_mix_weight_down.weight",
            ".input_mix_weight_up.weight",
            ".block_inject_weight.weight",
            ".ple.key_proj.weight",
            ".ple.value_proj.weight",
        )
    ):
        return True
    return False


def _emit_hf_tensor_group(
    rel_keys_and_arrays: list[tuple[str, str, np.ndarray]],
    out_tensors: dict[str, tuple[str, np.ndarray]],
    *,
    target_format: str,
    around_one: bool,
    hc_lowrank: int,
    hc_count: int,
    quantize_backbone: bool,
    backbone_bits: int,
    backbone_group_size: int,
) -> None:
    """Convert normalized HF backbone tensors and optionally quantize on CPU."""
    hc_merge_buf: dict[str, dict[str, tuple[str, np.ndarray]]] = {}

    def _emit_single(rel: str, tag: str, arr: np.ndarray) -> None:
        out_k = f"language_model.{rel}" if target_format == "tensorfold" else rel

        # CenteredRMSNorm handling
        if any(f".{rel}".endswith(sfx) or out_k.endswith(sfx) for sfx in _CENTERED_NORM_SUFFIXES):
            f32 = bf16_u16_to_f32(arr) if tag == "BF16" else arr.astype(np.float32)
            if target_format == "tensorfold":
                if around_one:
                    f32 = f32 - np.float32(1.0)
                out_tensors[out_k] = ("F32", f32)
            else:
                if not around_one:
                    f32 = f32 + np.float32(1.0)
                out_tensors[out_k] = ("BF16", f32_to_bf16_u16(f32))
            return

        # conv1d transpose: PyTorch [C, 1, K] -> MLX [C, K, 1]
        if rel.endswith("conv1d.weight") and arr.ndim == 3 and arr.shape[1] == 1:
            arr = np.ascontiguousarray(arr.transpose(0, 2, 1))
            if tag == "F32":
                out_tensors[out_k] = ("BF16", f32_to_bf16_u16(arr))
            else:
                out_tensors[out_k] = (tag, arr)
            return

        # linear_attn.A_log / dt_bias
        if rel.endswith((".linear_attn.A_log", ".linear_attn.dt_bias")):
            if target_format == "tensorfold":
                f32 = bf16_u16_to_f32(arr) if tag == "BF16" else arr.astype(np.float32)
                out_tensors[out_k] = ("F32", f32)
            else:
                u16 = arr if tag == "BF16" else f32_to_bf16_u16(arr)
                out_tensors[out_k] = ("BF16", u16)
            return

        # shared_expert_gate.weight -> BF16 [1, D] (or quantized if mlx_lm)
        if rel.endswith(".mlp.shared_expert_gate.weight"):
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            if target_format == "tensorfold" or not quantize_backbone:
                u16 = arr if tag == "BF16" else f32_to_bf16_u16(arr)
                out_tensors[out_k] = ("BF16", u16)
                return
            wq, sc, bi = quantize_affine_cpu(arr, tag, bits=backbone_bits, group_size=backbone_group_size)
            prefix = out_k[:-7]
            out_tensors[f"{prefix}.weight"] = ("U32", wq)
            out_tensors[f"{prefix}.scales"] = ("BF16", sc)
            out_tensors[f"{prefix}.biases"] = ("BF16", bi)
            return

        # HyperConnection split/merge between TensorFold and mlx_lm
        if ".input_mix_weight_down.weight" in rel or ".block_inject_weight.weight" in rel:
            if ".block_inject_weight.weight" in rel:
                base = rel[: -len(".block_inject_weight.weight")]
                role = "inject"
            else:
                base = rel[: -len(".input_mix_weight_down.weight")]
                role = "down"

            if target_format == "tensorfold" and role == "down" and arr.shape[0] == hc_lowrank + hc_count:
                _emit_single_quant_or_float(f"{base}.input_mix_weight_down.weight", tag, arr[:hc_lowrank])
                _emit_single_quant_or_float(f"{base}.block_inject_weight.weight", tag, arr[hc_lowrank:])
                return
            if target_format == "mlx_lm" and (
                role == "inject" or (role == "down" and arr.shape[0] == hc_lowrank and "hyper_connection_mixer" not in base)
            ):
                slot = hc_merge_buf.setdefault(base, {})
                slot[role] = (tag, arr)
                if "down" in slot and "inject" in slot:
                    t_d, a_d = slot["down"]
                    t_i, a_i = slot["inject"]
                    if t_d != t_i:
                        a_d = bf16_u16_to_f32(a_d) if t_d == "BF16" else a_d.astype(np.float32)
                        a_i = bf16_u16_to_f32(a_i) if t_i == "BF16" else a_i.astype(np.float32)
                        merged = f32_to_bf16_u16(np.concatenate([a_d, a_i], axis=0))
                        t_m = "BF16"
                    else:
                        merged = np.concatenate([a_d, a_i], axis=0)
                        t_m = t_d
                    _emit_single_quant_or_float(f"{base}.input_mix_weight_down.weight", t_m, merged)
                    del hc_merge_buf[base]
                return

        _emit_single_quant_or_float(rel, tag, arr)

    def _emit_single_quant_or_float(rel: str, tag: str, arr: np.ndarray) -> None:
        out_k = f"language_model.{rel}" if target_format == "tensorfold" else rel
        if quantize_backbone and _is_quantized_linear_rel(rel):
            wq, sc, bi = quantize_affine_cpu(arr, tag, bits=backbone_bits, group_size=backbone_group_size)
            prefix = out_k[:-7]
            out_tensors[f"{prefix}.weight"] = ("U32", wq)
            out_tensors[f"{prefix}.scales"] = ("BF16", sc)
            out_tensors[f"{prefix}.biases"] = ("BF16", bi)
        else:
            if tag == "F32" and not rel.endswith((".A_log", ".dt_bias")):
                out_tensors[out_k] = ("BF16", f32_to_bf16_u16(arr))
            else:
                out_tensors[out_k] = (tag, arr)

    for rel, tag, arr in rel_keys_and_arrays:
        _emit_single(rel, tag, arr)

    # Flush any un-merged hyper_connection_mixer down entries (combine=False has no block_inject_weight)
    for base, slot in hc_merge_buf.items():
        if "down" in slot:
            t_d, a_d = slot["down"]
            _emit_single_quant_or_float(f"{base}.input_mix_weight_down.weight", t_d, a_d)


def _normalize_hf_key(raw_key: str) -> str:
    if raw_key.startswith("model.language_model."):
        return "model." + raw_key[len("model.language_model.") :]
    if raw_key.startswith("language_model."):
        return raw_key[len("language_model.") :]
    return raw_key


def _splice_hf_bf16(
    input_dir: Path,
    out_dir: Path,
    cache_sf: SafetensorsFile,
    src_config: dict[str, Any],
    geom: PLEGeometry,
    *,
    target_format: str,
    mtp_cache_sf: SafetensorsFile | None,
    backbone_bits: int,
    backbone_group_size: int,
    keep_bf16_backbone: bool,
) -> tuple[dict[str, str], int, dict[str, Any]]:
    tensor_to_file, opened = load_checkpoint_index(input_dir)
    try:
        t = dict(src_config.get("text_config") or src_config)
        num_layers = int(t["num_hidden_layers"])
        num_experts = int(t["num_experts"])
        hc_lowrank = int(t.get("hc_lowrank", 256))
        hc_count = int(t.get("hc_count", 4))
        around_one = _detect_norms_around_one(tensor_to_file, opened)
        quantize_backbone = not keep_bf16_backbone

        layer_groups = _partition_layers(num_layers, max_files=8)
        ple_groups = (
            _partition_items(list(range(geom.split_ngram_parts)), max_files=8)
            if target_format == "tensorfold"
            else _partition_items(list(range(geom.heads)), max_files=min(4, geom.heads))
        )
        total_out_files = len(layer_groups) + 1 + len(ple_groups)

        layer_keys: dict[int, list[str]] = {i: [] for i in range(num_layers)}
        non_layer_keys: list[str] = []
        mtp_keys_in_src: list[str] = []

        for k in sorted(tensor_to_file):
            if _HEAD_KEY_RE.match(k) or _SHARD_KEY_RE.match(k):
                continue
            if k.startswith(("model.visual.", "visual.", "vision_tower.")):
                continue
            if k.endswith(_NGRAM_CONSTANTS):
                continue
            if k.startswith(("mtp.", "model.mtp.", "language_model.mtp.")):
                mtp_keys_in_src.append(k)
                continue
            m = _LAYER_IDX_RE.search(k)
            if m:
                layer_keys[int(m.group(1))].append(k)
            else:
                non_layer_keys.append(k)

        weight_map: dict[str, str] = {}
        total_bytes = 0
        out_idx = 1
        ple_const_prefix = f"language_model.model.layers.{geom.ple_layer_0}.ple.ple_embedding"

        def _collect_layer_tensors(raw_keys: list[str]) -> list[tuple[str, str, np.ndarray]]:
            items: list[tuple[str, str, np.ndarray]] = []
            per_expert_buf: dict[tuple[str, str], dict[int, tuple[str, np.ndarray]]] = {}
            for rk in raw_keys:
                rel = _normalize_hf_key(rk)
                tag, arr = opened[tensor_to_file[rk]].read_array(rk)

                if rel.endswith("mlp.experts.gate_up_proj") or rel.endswith("mlp.experts.gate_up_proj.weight"):
                    base = rel.split("mlp.experts.gate_up_proj")[0]
                    mid = arr.shape[-2] // 2
                    items.append((f"{base}mlp.switch_mlp.gate_proj.weight", tag, np.ascontiguousarray(arr[..., :mid, :])))
                    items.append((f"{base}mlp.switch_mlp.up_proj.weight", tag, np.ascontiguousarray(arr[..., mid:, :])))
                    continue
                if rel.endswith("mlp.experts.down_proj") or rel.endswith("mlp.experts.down_proj.weight"):
                    base = rel.split("mlp.experts.down_proj")[0]
                    items.append((f"{base}mlp.switch_mlp.down_proj.weight", tag, arr))
                    continue

                m_exp = _EXPERT_IDX_RE.match(rel)
                if m_exp:
                    base_p, e_idx, proj_name = m_exp.group(1), int(m_exp.group(2)), m_exp.group(3)
                    per_expert_buf.setdefault((base_p, proj_name), {})[e_idx] = (tag, arr)
                    continue

                items.append((rel, tag, arr))

            for (base_p, proj_name), exp_map in per_expert_buf.items():
                if len(exp_map) != num_experts:
                    raise ValueError(f"{base_p}.mlp.experts.*.{proj_name}: found {len(exp_map)}/{num_experts} experts")
                first_tag = exp_map[0][0]
                stacked = np.stack([exp_map[e][1] for e in range(num_experts)], axis=0)
                items.append((f"{base_p}.mlp.switch_mlp.{proj_name}.weight", first_tag, stacked))
            return items

        # 1. Decoder layers
        for grp in layer_groups:
            fname = f"model-{out_idx:05d}-of-{total_out_files:05d}.safetensors"
            tensors: dict[str, tuple[str, np.ndarray]] = {}
            for lidx in grp:
                items = _collect_layer_tensors(layer_keys[lidx])
                _emit_hf_tensor_group(
                    items,
                    tensors,
                    target_format=target_format,
                    around_one=around_one,
                    hc_lowrank=hc_lowrank,
                    hc_count=hc_count,
                    quantize_backbone=quantize_backbone,
                    backbone_bits=backbone_bits,
                    backbone_group_size=backbone_group_size,
                )
                if target_format == "tensorfold" and lidx == geom.ple_layer_0:
                    for cname in _NGRAM_CONSTANTS:
                        _, carr = cache_sf.read_array(cname)
                        tensors[f"{ple_const_prefix}.{cname}"] = ("I64", carr)
            sz = save_safetensors_raw(out_dir / fname, tensors, metadata={"format": "mlx"}, atomic=True)
            for k in tensors:
                weight_map[k] = fname
            total_bytes += sz
            del tensors
            out_idx += 1

        # 2. Non-layer weights + optional MTP
        fname = f"model-{out_idx:05d}-of-{total_out_files:05d}.safetensors"
        tensors = {}
        non_layer_items = _collect_layer_tensors(non_layer_keys)
        _emit_hf_tensor_group(
            non_layer_items,
            tensors,
            target_format=target_format,
            around_one=around_one,
            hc_lowrank=hc_lowrank,
            hc_count=hc_count,
            quantize_backbone=quantize_backbone,
            backbone_bits=backbone_bits,
            backbone_group_size=backbone_group_size,
        )

        mtp_spliced = False
        if target_format == "tensorfold":
            if mtp_keys_in_src:
                mtp_items = _collect_layer_tensors(mtp_keys_in_src)
                _emit_hf_tensor_group(
                    mtp_items,
                    tensors,
                    target_format=target_format,
                    around_one=around_one,
                    hc_lowrank=hc_lowrank,
                    hc_count=hc_count,
                    quantize_backbone=quantize_backbone,
                    backbone_bits=backbone_bits,
                    backbone_group_size=backbone_group_size,
                )
            elif mtp_cache_sf is not None and quantize_backbone:
                if backbone_group_size != 32:
                    raise ValueError(
                        f"MTP cache {mtp_cache_sf.path} uses group_size=32; pass --backbone-group-size 32 or --no-mtp"
                    )
                for k in mtp_cache_sf.header:
                    if k != "__metadata__":
                        tag, arr = mtp_cache_sf.read_array(k)
                        tensors[k] = (tag, arr)
                mtp_spliced = True

        sz = save_safetensors_raw(out_dir / fname, tensors, metadata={"format": "mlx"}, atomic=True)
        for k in tensors:
            weight_map[k] = fname
        total_bytes += sz
        del tensors
        out_idx += 1

        # 3. Cached 2-bit ALS PLE shards (or per-head tables for mlx_lm)
        ple_bytes = 0
        if target_format == "tensorfold":
            ple_prefix = f"language_model.model.layers.{geom.ple_layer_0}.ple.ple_embedding.ngram_embedding"
            for sh_group in ple_groups:
                fname = f"model-{out_idx:05d}-of-{total_out_files:05d}.safetensors"
                specs = _make_ple_shard_specs_from_cache(cache_sf, geom, sh_group, prefix=ple_prefix)
                sz = write_safetensors_streaming(out_dir / fname, specs, metadata={"format": "mlx"}, atomic=True)
                for s in specs:
                    weight_map[s.name] = fname
                ple_bytes += sz
                total_bytes += sz
                out_idx += 1
            out_cfg = build_tensorfold_config(
                src_config,
                geom,
                backbone_bits=backbone_bits,
                backbone_group_size=backbone_group_size,
                keep_bf16_backbone=keep_bf16_backbone,
                force_override_group_size=backbone_group_size,
            )
        else:
            ple_head_prefix = f"model.layers.{geom.ple_layer_0}.ple.ple_embedding.ngram_embedding"
            for h_group in ple_groups:
                fname = f"model-{out_idx:05d}-of-{total_out_files:05d}.safetensors"
                specs = _make_ple_head_specs_from_cache(cache_sf, geom, h_group, prefix=ple_head_prefix)
                sz = write_safetensors_streaming(out_dir / fname, specs, metadata={"format": "mlx"}, atomic=True)
                for s in specs:
                    weight_map[s.name] = fname
                ple_bytes += sz
                total_bytes += sz
                out_idx += 1
            out_cfg = build_mlx_lm_config(src_config, geom)
            if quantize_backbone:
                q_over = {"group_size": backbone_group_size, "bits": backbone_bits, "mode": "affine"}
                for k in list(out_cfg["quantization"]):
                    if k in ("group_size", "bits", "mode"):
                        out_cfg["quantization"][k] = q_over[k]
                out_cfg["quantization_config"] = json.loads(json.dumps(out_cfg["quantization"]))
            else:
                out_cfg["quantization"] = {
                    k: v for k, v in out_cfg["quantization"].items()
                    if k in ("group_size", "bits", "mode") or "ngram_embedding" in k
                }
                out_cfg["quantization"]["bits"] = 2
                out_cfg["quantization"]["group_size"] = 64
                out_cfg["quantization_config"] = json.loads(json.dumps(out_cfg["quantization"]))

        (out_dir / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")
        return weight_map, total_bytes, {
            "pipeline": f"hf_bf16 -> {target_format}",
            "ple_bytes": ple_bytes,
            "mtp_spliced": mtp_spliced,
            "quantized_backbone": quantize_backbone,
            "backbone_bits": backbone_bits if quantize_backbone else 16,
            "backbone_group_size": backbone_group_size if quantize_backbone else None,
        }
    finally:
        for sf in opened.values():
            sf.close()


def verify_checkpoint(
    model_dir: Path,
    *,
    working_set_limit_bytes: int = DEFAULT_M5_WORKING_SET_BYTES,
) -> dict[str, Any]:
    """Verify structural integrity, index accuracy, PLE 2-bit config, and M5 Max GPU-residency."""
    model_dir = Path(model_dir)
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    idx_path = model_dir / "model.safetensors.index.json"
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = idx["weight_map"]
    meta_total = int((idx.get("metadata") or {}).get("total_size", -1))

    tensor_to_file, opened = load_checkpoint_index(model_dir)
    try:
        actual_keys = set(tensor_to_file.keys())
        index_keys = set(weight_map.keys())
        if actual_keys != index_keys:
            raise ValueError(f"weight_map mismatch vs safetensors headers ({len(index_keys)} vs {len(actual_keys)})")

        actual_total_bytes = sum(p.stat().st_size for p in opened)
        if meta_total != actual_total_bytes:
            raise ValueError(f"index metadata.total_size={meta_total} != actual disk bytes={actual_total_bytes}")

        geom = derive_ple_geometry(cfg)
        fmt = detect_checkpoint_format(model_dir, config=cfg, keys=actual_keys)

        ple_tensor_bytes = 0
        ple_count = 0
        if fmt == "tensorfold_mlx":
            for sh in range(geom.split_ngram_parts):
                wk = f"language_model.model.layers.{geom.ple_layer_0}.ple.ple_embedding.ngram_embedding.shard_{sh}.weight"
                sk = wk[:-7] + ".scales"
                bk = wk[:-7] + ".biases"
                for k in (wk, sk, bk):
                    e = opened[tensor_to_file[k]].entry(k)
                    ple_tensor_bytes += e["data_offsets"][1] - e["data_offsets"][0]
                we = opened[tensor_to_file[wk]].entry(wk)
                se = opened[tensor_to_file[sk]].entry(sk)
                if tuple(we["shape"]) != (geom.shard_rows[sh], (geom.dims * 2) // 32):
                    raise ValueError(f"{wk} unexpected shape {we['shape']}")
                if tuple(se["shape"]) != (geom.shard_rows[sh], geom.dims // 64):
                    raise ValueError(f"{sk} unexpected shape {se['shape']}")
                q_spec = _resolve_quant_for_path(
                    cfg, f"model.layers.{geom.ple_layer_0}.ple.ple_embedding.ngram_embedding.shards.{sh}"
                )
                if q_spec != (2, 64):
                    raise ValueError(f"Missing/wrong config.json 2-bit g64 override for shard {sh}: {q_spec}")
                ple_count += 1
        elif fmt == "mlx_lm_4bit":
            for h in range(geom.heads):
                wk = f"model.layers.{geom.ple_layer_0}.ple.ple_embedding.ngram_embedding.{h}.weight"
                sk = wk[:-7] + ".scales"
                for k in (wk, sk, wk[:-7] + ".biases"):
                    e = opened[tensor_to_file[k]].entry(k)
                    ple_tensor_bytes += e["data_offsets"][1] - e["data_offsets"][0]
                we = opened[tensor_to_file[wk]].entry(wk)
                if tuple(we["shape"]) != (geom.head_vocab_sizes[h], (geom.dims * 2) // 32):
                    raise ValueError(f"{wk} unexpected shape {we['shape']}")
                q_spec = _resolve_quant_for_path(
                    cfg, f"model.layers.{geom.ple_layer_0}.ple.ple_embedding.ngram_embedding.{h}"
                )
                if q_spec != (2, 64):
                    raise ValueError(f"Missing/wrong config.json 2-bit g64 override for head {h}: {q_spec}")
                ple_count += 1
        else:
            raise ValueError(f"Checkpoint {model_dir} is still unquantized format {fmt}")

        has_mtp = any(".mtp." in k or k.startswith("mtp.") for k in actual_keys)
        if fmt == "tensorfold_mlx" and has_mtp:
            main_around_one = _detect_norms_around_one(tensor_to_file, opened)
            mtp_norm_k = next(
                (k for k in actual_keys if k.endswith(("mtp.pre_fc_norm_embedding.weight", "mtp.layers.0.attn_hyper_connection.hc_norm.weight"))),
                None,
            )
            if mtp_norm_k is not None:
                mtp_mean = float(opened[tensor_to_file[mtp_norm_k]].read_f32(mtp_norm_k).mean())
                mtp_around_one = mtp_mean > 0.4
                if main_around_one != mtp_around_one:
                    raise ValueError(
                        f"Norm centering mismatch between backbone (around_one={main_around_one}) "
                        f"and MTP (around_one={mtp_around_one}, mean={mtp_mean:.3f})"
                    )
        gpu_resident = actual_total_bytes <= working_set_limit_bytes
        return {
            "checkpoint_dir": str(model_dir),
            "format": fmt,
            "total_tensors": len(actual_keys),
            "total_shards": len(opened),
            "total_bytes": actual_total_bytes,
            "total_gb": round(actual_total_bytes / 1e9, 3),
            "total_gib": round(actual_total_bytes / (1024**3), 3),
            "ple_tensor_bytes": ple_tensor_bytes,
            "ple_gb": round(ple_tensor_bytes / 1e9, 3),
            "ple_units_verified": ple_count,
            "has_mtp": has_mtp,
            "m5_working_set_limit_gb": round(working_set_limit_bytes / 1e9, 3),
            "gpu_resident_on_48gb_m5": gpu_resident,
        }
    finally:
        for sf in opened.values():
            sf.close()


def splice_checkpoint(
    input_dir: Path,
    out_dir: Path,
    *,
    cache_path: Path = DEFAULT_CACHE_PATH,
    mtp_cache_path: Path | None = None,
    no_mtp: bool = False,
    target_format: str = "tensorfold",
    link_unchanged: bool = False,
    backbone_bits: int = 4,
    backbone_group_size: int = 32,
    keep_bf16_backbone: bool = False,
    verify: bool = True,
) -> dict[str, Any]:
    """Splice cached 2-bit ALS PLE into any TensorFold, mlx_lm 4-bit, or merged HF BF16 Qwen4 checkpoint."""
    t0 = time.perf_counter()
    input_dir = Path(input_dir)
    out_dir = Path(out_dir)
    cache_path = Path(cache_path).expanduser()

    if input_dir.resolve() == out_dir.resolve():
        raise ValueError("Refusing in-place overwrite: --out must differ from --input")
    if target_format not in ("tensorfold", "mlx_lm"):
        raise ValueError(f"Unsupported --target-format={target_format!r}")

    src_config = json.loads((input_dir / "config.json").read_text(encoding="utf-8"))
    geom = derive_ple_geometry(src_config)
    verify_ple_cache(cache_path, expected_geom=geom)

    src_format = detect_checkpoint_format(input_dir, config=src_config)
    if src_format == "tensorfold_mlx" and target_format != "tensorfold":
        raise ValueError("Splicing tensorfold_mlx -> mlx_lm is not supported; use --target-format tensorfold")

    resolved_mtp: Path | None = None
    if not no_mtp:
        cand = Path(mtp_cache_path).expanduser() if mtp_cache_path is not None else DEFAULT_MTP_CACHE_PATH
        if cand.is_file():
            resolved_mtp = cand

    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("model*.safetensors*"):
        old.unlink()

    with SafetensorsFile(cache_path) as cache_sf:
        mtp_cm: Any = SafetensorsFile(resolved_mtp) if resolved_mtp is not None else contextlib.nullcontext(None)
        with mtp_cm as mtp_sf:
            if src_format == "tensorfold_mlx":
                weight_map, total_bytes, details = _splice_tensorfold_to_tensorfold(
                    input_dir, out_dir, cache_sf, src_config, geom,
                    mtp_cache_sf=mtp_sf, link_unchanged=link_unchanged,
                )
            elif src_format == "mlx_lm_4bit":
                if target_format == "mlx_lm":
                    weight_map, total_bytes, details = _splice_mlx_lm_to_mlx_lm(
                        input_dir, out_dir, cache_sf, src_config, geom, link_unchanged=link_unchanged,
                    )
                else:
                    weight_map, total_bytes, details = _splice_mlx_lm_to_tensorfold(
                        input_dir, out_dir, cache_sf, src_config, geom,
                        mtp_cache_sf=mtp_sf, backbone_group_size=backbone_group_size,
                    )
            else:
                weight_map, total_bytes, details = _splice_hf_bf16(
                    input_dir, out_dir, cache_sf, src_config, geom,
                    target_format=target_format,
                    mtp_cache_sf=mtp_sf,
                    backbone_bits=backbone_bits,
                    backbone_group_size=backbone_group_size,
                    keep_bf16_backbone=keep_bf16_backbone,
                )

    copied_support = _copy_support_files(
        input_dir, out_dir, symlink=link_unchanged and src_format == "tensorfold_mlx"
    )
    index_obj = {"metadata": {"total_size": total_bytes}, "weight_map": weight_map}
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(index_obj, indent=2) + "\n", encoding="utf-8")

    summary: dict[str, Any] = {
        "input_dir": str(input_dir),
        "out_dir": str(out_dir),
        "source_format": src_format,
        "target_format": target_format,
        "cache_path": str(cache_path),
        "mtp_cache_path": str(resolved_mtp) if resolved_mtp is not None else None,
        "total_bytes": total_bytes,
        "total_gb": round(total_bytes / 1e9, 3),
        "total_gib": round(total_bytes / (1024**3), 3),
        "support_files": copied_support,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        **details,
    }
    if verify and not keep_bf16_backbone:
        summary["verification"] = verify_checkpoint(out_dir)
    return summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Qwen4 Reusable 2-Bit ALS PLE Extractor, Cache & Checkpoint Splicer (100% CPU)",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_ext = sub.add_parser("extract", help="Extract & cache 2-bit ALS PLE table once")
    p_ext.add_argument("--source", type=Path, required=True, help="Source Qwen4 checkpoint directory")
    p_ext.add_argument("--cache", type=Path, default=DEFAULT_CACHE_PATH, help="Output PLE safetensors cache path")
    p_ext.add_argument("--mtp-cache", type=Path, default=DEFAULT_MTP_CACHE_PATH, help="Optional MTP cache output path")
    p_ext.add_argument("--no-mtp-cache", action="store_true", help="Skip extracting companion MTP cache")
    p_ext.add_argument("--als-iters", type=int, default=6, help="ALS iterations if quantizing from BF16/4-bit")
    p_ext.add_argument("--force", action="store_true", help="Rebuild cache even if valid file already exists")
    p_ext.add_argument("--verify-sha", action="store_true", help="Compute SHA-256 of extracted cache file")

    p_spl = sub.add_parser("splice", help="Splice cached 2-bit ALS PLE into a fine-tuned HF BF16 or MLX checkpoint")
    p_spl.add_argument("--input", type=Path, required=True, help="Input Qwen4 checkpoint (HF BF16, mlx_lm 4-bit, or TensorFold)")
    p_spl.add_argument("--out", type=Path, required=True, help="Output spliced checkpoint directory")
    p_spl.add_argument("--cache", type=Path, default=DEFAULT_CACHE_PATH, help="2-bit ALS PLE safetensors cache path")
    p_spl.add_argument("--mtp-cache", type=Path, default=DEFAULT_MTP_CACHE_PATH, help="Optional MTP cache to splice if absent")
    p_spl.add_argument("--no-mtp", action="store_true", help="Do not splice companion MTP head")
    p_spl.add_argument(
        "--target-format",
        choices=["tensorfold", "mlx_lm"],
        default="tensorfold",
        help="Output checkpoint layout (`tensorfold` default for M5 Max Super-Stack; `mlx_lm` preserves mlx_lm layout)",
    )
    p_spl.add_argument(
        "--link-unchanged",
        action="store_true",
        help="Symlink unchanged backbone shards instead of copying (for tensorfold/mlx_lm same-format splices)",
    )
    p_spl.add_argument("--backbone-bits", type=int, default=4, choices=[2, 3, 4, 6, 8], help="Backbone bits when quantizing HF BF16")
    p_spl.add_argument("--backbone-group-size", type=int, default=32, choices=[32, 64, 128], help="Backbone group_size (32 unlocks Metal 4 R06/R07/R15)")
    p_spl.add_argument("--keep-bf16-backbone", action="store_true", help="Keep HF BF16 backbone unquantized while splicing 2-bit ALS PLE")
    p_spl.add_argument("--no-verify", action="store_true", help="Skip post-splice structural verification")

    p_ver = sub.add_parser("verify", help="Verify a PLE cache file or spliced checkpoint directory")
    p_ver.add_argument("--cache", type=Path, default=None, help="Verify a PLE cache safetensors file")
    p_ver.add_argument("--checkpoint", type=Path, default=None, help="Verify a spliced checkpoint directory")
    p_ver.add_argument("--verify-sha", action="store_true", help="Compute SHA-256 of cache file")

    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "extract":
        res = extract_ple_cache(
            args.source,
            args.cache,
            force=args.force,
            als_iters=args.als_iters,
            mtp_cache_path=None if args.no_mtp_cache else args.mtp_cache,
        )
        if args.verify_sha and "sha256" not in res:
            res["sha256"] = sha256_file(args.cache.expanduser())
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "splice":
        res = splice_checkpoint(
            args.input,
            args.out,
            cache_path=args.cache,
            mtp_cache_path=args.mtp_cache,
            no_mtp=args.no_mtp,
            target_format=args.target_format,
            link_unchanged=args.link_unchanged,
            backbone_bits=args.backbone_bits,
            backbone_group_size=args.backbone_group_size,
            keep_bf16_backbone=args.keep_bf16_backbone,
            verify=not args.no_verify,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "verify":
        out: dict[str, Any] = {}
        if args.cache is not None:
            out["cache"] = verify_ple_cache(args.cache.expanduser(), verify_sha=args.verify_sha)
        if args.checkpoint is not None:
            out["checkpoint"] = verify_checkpoint(args.checkpoint)
        if not out:
            raise SystemExit("Pass --cache and/or --checkpoint to verify")
        print(json.dumps(out, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
