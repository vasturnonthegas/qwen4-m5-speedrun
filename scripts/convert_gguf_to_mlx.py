#!/usr/bin/env python3
"""Exact GGUF -> MLX Affine (tensorfold qwen4_exp) Converter for Qwen4-35B-A3B.

Converts Qwen4-35B-A3B-Q4_K_M.gguf into a 100% faithful tensorfold-compatible
MLX affine 4-bit (group_size=32) checkpoint including:
  - All 40 decoder layers (30 GatedDeltaNet + 10 Sparse Attention + HyperConnections + 256-expert MoE)
  - Layer 1 PLE / Engram n-gram table (160,003,584 x 128 -> 128 shards, host-mmap compatible)
  - Built-in MTP drafting head (blk.40 -> language_model.mtp.*)
  - Exact offline tokenizer (tokenizer.json, tokenizer_config.json, chat_template.jinja)
  - Exact config.json, generation_config.json, model.safetensors.index.json

Runs 100% on CPU (libggml-cpu.dylib NEON dequant + MLX CPU quantize) with zero GPU lock contention.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers

DEFAULT_GGUF = Path(os.environ.get("QWEN4_GGUF_PATH", "./weights/Qwen4-35B-A3B-Q4_K_M.gguf"))
DEFAULT_OUT = Path(os.environ.get("QWEN4_MLX_OUT", "./weights/qwen4-35b-a3b-mlx-4bit"))
LIBGGML_CPU = Path(os.environ.get("LIBGGML_CPU_PATH", "/opt/homebrew/lib/libggml-cpu.dylib"))

# GGUF tensor type constants
GGML_F32 = 0
GGML_F16 = 1
GGML_Q5_0 = 6
GGML_Q4_K = 12
GGML_Q6_K = 14
GGML_BF16 = 30

# Exact Qwen4 pre-tokenizer regex verified from libllama.dylib (pre_type 0x2e, 29/29 exact token count match)
QWEN4_PRE_REGEX = (
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


# ---------------------------------------------------------------------------
# GGUF Parser
# ---------------------------------------------------------------------------
def _read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8")


def _read_val(f, vtype: int) -> Any:
    if vtype == 0: return struct.unpack("<B", f.read(1))[0]
    if vtype == 1: return struct.unpack("<b", f.read(1))[0]
    if vtype == 2: return struct.unpack("<H", f.read(2))[0]
    if vtype == 3: return struct.unpack("<h", f.read(2))[0]
    if vtype == 4: return struct.unpack("<I", f.read(4))[0]
    if vtype == 5: return struct.unpack("<i", f.read(4))[0]
    if vtype == 6: return struct.unpack("<f", f.read(4))[0]
    if vtype == 7: return struct.unpack("<?", f.read(1))[0]
    if vtype == 8: return _read_str(f)
    if vtype == 9:
        et = struct.unpack("<I", f.read(4))[0]
        cnt = struct.unpack("<Q", f.read(8))[0]
        if et in (0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12):
            fmt_map = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
            sz_map = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            return list(struct.unpack(f"<{cnt}{fmt_map[et]}", f.read(cnt * sz_map[et])))
        return [_read_val(f, et) for _ in range(cnt)]
    if vtype == 10: return struct.unpack("<Q", f.read(8))[0]
    if vtype == 11: return struct.unpack("<q", f.read(8))[0]
    if vtype == 12: return struct.unpack("<d", f.read(8))[0]
    raise ValueError(f"Unknown GGUF metadata type {vtype}")


def parse_gguf(path: Path) -> tuple[dict[str, Any], dict[str, tuple[tuple[int, ...], int, int]], int]:
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Invalid GGUF magic: {magic!r}")
        _version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        kv: dict[str, Any] = {}
        for _ in range(n_kv):
            k = _read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            kv[k] = _read_val(f, vt)
        tmap: dict[str, tuple[tuple[int, ...], int, int]] = {}
        for _ in range(n_tensors):
            name = _read_str(f)
            ndims = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{ndims}Q", f.read(8 * ndims))
            ttype = struct.unpack("<I", f.read(4))[0]
            offset = struct.unpack("<Q", f.read(8))[0]
            tmap[name] = (dims, ttype, offset)
        align = int(kv.get("general.alignment", 32))
        pos = f.tell()
        data_offset = ((pos + align - 1) // align) * align
    return kv, tmap, data_offset


# ---------------------------------------------------------------------------
# Fast multithreaded bit-exact libggml-cpu.dylib dequantizer
# ---------------------------------------------------------------------------
class GGMLDequantizer:
    def __init__(self, gguf_path: Path, tmap: dict, data_offset: int, threads: int = 12):
        self.gguf_path = gguf_path
        self.tmap = tmap
        self.data_offset = data_offset
        self.threads = threads
        self.consumed: set[str] = set()
        self._f = open(gguf_path, "rb")

        lib = ctypes.CDLL(str(LIBGGML_CPU))
        self._dq = {}
        for gtype, fn_name, bsize, bbytes in [
            (GGML_Q5_0, "dequantize_row_q5_0", 32, 22),
            (GGML_Q4_K, "dequantize_row_q4_K", 256, 144),
            (GGML_Q6_K, "dequantize_row_q6_K", 256, 210),
        ]:
            fn = getattr(lib, fn_name)
            fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
            fn.restype = None
            self._dq[gtype] = (fn, bsize, bbytes)
        self._pool = ThreadPoolExecutor(max_workers=threads)

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        self._f.close()

    def _dequant_blocks(self, raw: np.ndarray, nelems: int, gtype: int) -> np.ndarray:
        fn, bsize, bbytes = self._dq[gtype]
        assert nelems % bsize == 0
        n_blocks = nelems // bsize
        out = np.empty(nelems, dtype=np.float32)
        if n_blocks < 4096 or self.threads <= 1:
            fn(raw.ctypes.data, out.ctypes.data, nelems)
            return out

        def work(tid: int) -> None:
            b0 = (n_blocks * tid) // self.threads
            b1 = (n_blocks * (tid + 1)) // self.threads
            if b1 > b0:
                fn(raw.ctypes.data + b0 * bbytes, out.ctypes.data + b0 * bsize * 4, (b1 - b0) * bsize)

        list(self._pool.map(work, range(self.threads)))
        return out

    def read_f32(self, name: str) -> np.ndarray:
        """Read and dequantize tensor to float32 in C/NumPy row-major shape (reversed GGUF dims)."""
        if name not in self.tmap:
            raise KeyError(f"Missing GGUF tensor: {name}")
        self.consumed.add(name)
        dims, ttype, off = self.tmap[name]
        shape = tuple(reversed(dims))
        nelems = int(np.prod(shape))
        self._f.seek(self.data_offset + off)
        if ttype == GGML_F32:
            arr = np.frombuffer(self._f.read(nelems * 4), dtype=np.float32).copy()
        elif ttype == GGML_F16:
            arr = np.frombuffer(self._f.read(nelems * 2), dtype=np.float16).astype(np.float32)
        elif ttype == GGML_BF16:
            u16 = np.frombuffer(self._f.read(nelems * 2), dtype=np.uint16)
            arr = (u16.astype(np.uint32) << 16).view(np.float32)
        elif ttype in self._dq:
            _, bsize, bbytes = self._dq[ttype]
            nbytes = (nelems // bsize) * bbytes
            raw = np.frombuffer(self._f.read(nbytes), dtype=np.uint8)
            arr = self._dequant_blocks(raw, nelems, ttype)
        else:
            raise ValueError(f"Unsupported GGUF tensor type {ttype} for {name}")
        return arr.reshape(shape)

    def read_q5_0_rows(self, name: str, row_start: int, row_count: int) -> np.ndarray:
        """Stream a slice of rows [row_start : row_start + row_count, cols] from a 2D Q5_0 tensor."""
        self.consumed.add(name)
        dims, ttype, off = self.tmap[name]
        assert ttype == GGML_Q5_0 and len(dims) == 2
        cols, total_rows = dims[0], dims[1]
        assert 0 <= row_start and row_start + row_count <= total_rows
        assert cols % 32 == 0
        row_bytes = (cols // 32) * 22
        self._f.seek(self.data_offset + off + row_start * row_bytes)
        raw = np.frombuffer(self._f.read(row_count * row_bytes), dtype=np.uint8)
        arr = self._dequant_blocks(raw, row_count * cols, GGML_Q5_0)
        return arr.reshape(row_count, cols)


# ---------------------------------------------------------------------------
# MLX CPU Quantizer
# ---------------------------------------------------------------------------
def quantize_affine(arr_f32: np.ndarray, *, bits: int = 4, group_size: int = 32) -> tuple[mx.array, mx.array, mx.array]:
    """Quantize a float32 NumPy weight array to MLX affine (uint32, bfloat16, bfloat16) on CPU."""
    w = mx.array(np.ascontiguousarray(arr_f32)).astype(mx.bfloat16)
    wq, sc, bi = mx.quantize(w, group_size=group_size, bits=bits, stream=mx.cpu)
    mx.eval(wq, sc, bi)
    return wq, sc, bi


def put_quantized(out: dict[str, mx.array], prefix: str, arr_f32: np.ndarray, *, bits: int = 4, group_size: int = 32) -> None:
    wq, sc, bi = quantize_affine(arr_f32, bits=bits, group_size=group_size)
    out[f"{prefix}.weight"] = wq
    out[f"{prefix}.scales"] = sc
    out[f"{prefix}.biases"] = bi


def centered_norm(arr_f32: np.ndarray) -> mx.array:
    """GGUF stores gamma; tensorfold CenteredRMSNorm stores (gamma - 1.0) in float32."""
    w = mx.array((arr_f32 - np.float32(1.0)).astype(np.float32))
    mx.eval(w)
    return w


def to_bf16(arr_f32: np.ndarray) -> mx.array:
    w = mx.array(np.ascontiguousarray(arr_f32)).astype(mx.bfloat16)
    mx.eval(w)
    return w


def to_f32(arr_f32: np.ndarray) -> mx.array:
    w = mx.array(np.ascontiguousarray(arr_f32, dtype=np.float32))
    mx.eval(w)
    return w


# ---------------------------------------------------------------------------
# Metadata & Offline Tokenizer Export
# ---------------------------------------------------------------------------
def build_config(kv: dict[str, Any], *, bits: int = 4, group_size: int = 32,
                 lm_head_bits: int | None = None, embed_bits: int | None = None) -> dict[str, Any]:
    n_main = int(kv["qwen4exp.block_count"]) - int(kv.get("qwen4exp.nextn_predict_layers", 1))
    assert n_main == 40
    rec = kv["qwen4exp.attention.recurrent_layers"][:n_main]
    layer_types = ["linear_attention" if r else "full_attention" for r in rec]
    # GGUF ple.layers is 0-indexed ([1] -> blk.1), whereas tensorfold Config.ple_layer_ids is 1-indexed (index+1 -> [2])
    ple_layer_ids = [int(i) + 1 for i in kv["qwen4exp.ple.layers"]]
    head_dim = int(kv["qwen4exp.attention.key_length"])
    rotary_dim = int(kv["qwen4exp.rope.dimension_count"])
    ple_eos = int(kv["qwen4exp.ple.eos_token_id"])
    tok_eos = int(kv["tokenizer.ggml.eos_token_id"])
    eos_list = [ple_eos] if ple_eos == tok_eos else [ple_eos, tok_eos]

    # Exact divisor so ceil(sum(head_vocab_sizes) / div) * div == 160,003,584
    ple_heads = (int(kv["qwen4exp.ple.ngram_size"]) - 1) * int(kv["qwen4exp.ple.heads_per_ngram"])
    ple_embed_dim = int(kv["qwen4exp.embedding_length_per_layer_input"]) * ple_heads  # 128 * 16 = 2048

    quant_block: dict[str, Any] = {
        "group_size": group_size,
        "bits": bits,
        "mode": "affine",
    }
    if lm_head_bits is not None and lm_head_bits != bits:
        quant_block["lm_head"] = {"bits": lm_head_bits, "group_size": group_size, "mode": "affine"}
    if embed_bits is not None and embed_bits != bits:
        quant_block["model.embed_tokens"] = {"bits": embed_bits, "group_size": group_size, "mode": "affine"}

    return {
        "model_type": "qwen4_exp",
        "architectures": ["Qwen4ExpForCausalLM"],
        "hidden_size": int(kv["qwen4exp.embedding_length"]),
        "num_hidden_layers": n_main,
        "layer_types": layer_types,
        "vocab_size": len(kv["tokenizer.ggml.tokens"]),
        "max_position_embeddings": int(kv["qwen4exp.context_length"]),
        "rms_norm_eps": 1e-6,
        "num_attention_heads": int(kv["qwen4exp.attention.head_count"]),
        "num_key_value_heads": int(kv["qwen4exp.attention.head_count_kv"]),
        "head_dim": head_dim,
        "rope_parameters": {
            "rope_theta": float(kv["qwen4exp.rope.freq_base"]),
            "partial_rotary_factor": rotary_dim / head_dim,
        },
        "linear_num_key_heads": int(kv["qwen4exp.ssm.group_count"]),
        "linear_num_value_heads": int(kv["qwen4exp.ssm.time_step_rank"]),
        "linear_key_head_dim": int(kv["qwen4exp.ssm.state_size"]),
        "linear_value_head_dim": int(kv["qwen4exp.ssm.inner_size"]) // int(kv["qwen4exp.ssm.time_step_rank"]),
        "linear_conv_kernel_dim": int(kv["qwen4exp.ssm.conv_kernel"]),
        "output_gate_type": "sigmoid",
        "num_experts": int(kv["qwen4exp.expert_count"]),
        "num_experts_per_tok": int(kv["qwen4exp.expert_used_count"]),
        "moe_intermediate_size": int(kv["qwen4exp.expert_feed_forward_length"]),
        "shared_expert_intermediate_size": int(kv["qwen4exp.expert_shared_feed_forward_length"]),
        "hc_count": int(kv["qwen4exp.hyper_connection.count"]),
        "hc_lowrank": int(kv["qwen4exp.hyper_connection.low_rank"]),
        "indexer_n_heads": int(kv["qwen4exp.attention.indexer.head_count"]),
        "indexer_head_dim": int(kv["qwen4exp.attention.indexer.key_length"]),
        "indexer_budget": int(kv["qwen4exp.attention.indexer.top_k"]),
        "indexer_compress_ratio": 4,
        "ple_layer_ids": ple_layer_ids,
        "ple_embed_dim": ple_embed_dim,
        "ple_conv_kernel_size": int(kv["qwen4exp.ple.conv_kernel"]),
        "ngram_size": int(kv["qwen4exp.ple.ngram_size"]),
        "heads_per_ngram": int(kv["qwen4exp.ple.heads_per_ngram"]),
        "ngram_vocab_size_base": 10_000_000,
        "make_ngram_vocab_size_divisible_by": 512,
        "split_ngram_parts": 128,
        "seed": 1234,
        "eos_token_id": eos_list,
        "pad_token_id": int(kv["tokenizer.ggml.padding_token_id"]),
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "quantization": quant_block,
        "quantization_config": quant_block,
    }


def export_tokenizer_and_configs(kv: dict[str, Any], out_dir: Path, config: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    gen_cfg = {
        "do_sample": True,
        "temperature": float(kv.get("general.sampling.temp", 1.0)),
        "top_k": int(kv.get("general.sampling.top_k", 20)),
        "top_p": round(float(kv.get("general.sampling.top_p", 0.95)), 4),
        "eos_token_id": config["eos_token_id"],
        "pad_token_id": config["pad_token_id"],
    }
    (out_dir / "generation_config.json").write_text(json.dumps(gen_cfg, indent=2) + "\n")

    tokens = kv["tokenizer.ggml.tokens"]
    ttypes = kv["tokenizer.ggml.token_type"]
    merges = [tuple(m.split(" ")) for m in kv["tokenizer.ggml.merges"]]
    vocab = {t: i for i, t in enumerate(tokens)}

    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges, byte_fallback=False))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(pattern=Regex(QWEN4_PRE_REGEX), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()

    added_tokens_decoder: dict[str, Any] = {}
    special_objs = []
    regular_added_objs = []
    for i, (t, tt) in enumerate(zip(tokens, ttypes)):
        if tt != 1:
            is_special = t.startswith("<|") and t.endswith("|>")
            obj = AddedToken(t, single_word=False, lstrip=False, rstrip=False, normalized=False, special=is_special)
            if is_special:
                special_objs.append(obj)
            else:
                regular_added_objs.append(obj)
            added_tokens_decoder[str(i)] = {
                "content": t,
                "lstrip": False,
                "normalized": False,
                "rstrip": False,
                "single_word": False,
                "special": is_special,
            }
    if special_objs:
        tok.add_special_tokens(special_objs)
    if regular_added_objs:
        tok.add_tokens(regular_added_objs)
    tok.save(str(out_dir / "tokenizer.json"))

    chat_template = kv["tokenizer.chat_template"]
    (out_dir / "chat_template.jinja").write_text(chat_template)

    eos_str = tokens[int(kv["tokenizer.ggml.eos_token_id"])]
    pad_str = tokens[int(kv["tokenizer.ggml.padding_token_id"])]
    tok_cfg = {
        "tokenizer_class": "Qwen2TokenizerFast",
        "auto_map": {},
        "add_bos_token": bool(kv.get("tokenizer.ggml.add_bos_token", False)),
        "add_prefix_space": False,
        "bos_token": None,
        "clean_up_tokenization_spaces": bool(kv.get("tokenizer.ggml.clean_spaces", False)),
        "eos_token": eos_str,
        "pad_token": pad_str,
        "unk_token": None,
        "model_max_length": int(kv["qwen4exp.context_length"]),
        "added_tokens_decoder": added_tokens_decoder,
        "chat_template": chat_template,
    }
    (out_dir / "tokenizer_config.json").write_text(json.dumps(tok_cfg, indent=2, ensure_ascii=False) + "\n")
    print(f"[export] Wrote config.json, generation_config.json, tokenizer.json, tokenizer_config.json, chat_template.jinja", flush=True)


# ---------------------------------------------------------------------------
# Layer Conversion Helpers
# ---------------------------------------------------------------------------
def convert_hc(dq: GGMLDequantizer, out: dict[str, mx.array], blk_prefix: str, mlx_prefix: str, kind: str,
               *, bits: int, group_size: int) -> None:
    """Convert attn or ffn hyper-connection block (norm + down/inject split + up)."""
    out[f"{mlx_prefix}.hc_norm.weight"] = centered_norm(dq.read_f32(f"{blk_prefix}.hc_{kind}_norm.weight"))
    down_inj = dq.read_f32(f"{blk_prefix}.hc_{kind}_down_inject.weight")  # (260, 8192)
    assert down_inj.shape == (260, 8192), f"Unexpected {kind} down_inject shape {down_inj.shape}"
    # Verified from libllama.dylib build_hc_mix: rows [0:256] = down, rows [256:260] = inject
    put_quantized(out, f"{mlx_prefix}.input_mix_weight_down", down_inj[:256], bits=bits, group_size=group_size)
    put_quantized(out, f"{mlx_prefix}.block_inject_weight", down_inj[256:], bits=bits, group_size=group_size)
    up = dq.read_f32(f"{blk_prefix}.hc_{kind}_up.weight")  # (8192, 256)
    assert up.shape == (8192, 256)
    put_quantized(out, f"{mlx_prefix}.input_mix_weight_up", up, bits=bits, group_size=group_size)


def convert_moe(dq: GGMLDequantizer, out: dict[str, mx.array], blk_prefix: str, mlx_prefix: str,
                *, bits: int, group_size: int) -> None:
    """Convert SparseMoE block (bf16 router + quantized 256 routed experts + shared expert + bf16 shared gate)."""
    gate = dq.read_f32(f"{blk_prefix}.ffn_gate_inp.weight")  # (256, 2048)
    assert gate.shape == (256, 2048)
    out[f"{mlx_prefix}.gate.weight"] = to_bf16(gate)

    sh_gate = dq.read_f32(f"{blk_prefix}.ffn_gate_inp_shexp.weight")  # (2048,)
    assert sh_gate.shape == (2048,)
    out[f"{mlx_prefix}.shared_expert_gate.weight"] = to_bf16(sh_gate.reshape(1, 2048))

    for gname, mname, exp_shape in [
        ("ffn_gate_exps.weight", "switch_mlp.gate_proj", (256, 512, 2048)),
        ("ffn_up_exps.weight", "switch_mlp.up_proj", (256, 512, 2048)),
        ("ffn_down_exps.weight", "switch_mlp.down_proj", (256, 2048, 512)),
        ("ffn_gate_shexp.weight", "shared_expert.gate_proj", (512, 2048)),
        ("ffn_up_shexp.weight", "shared_expert.up_proj", (512, 2048)),
        ("ffn_down_shexp.weight", "shared_expert.down_proj", (2048, 512)),
    ]:
        arr = dq.read_f32(f"{blk_prefix}.{gname}")
        assert arr.shape == exp_shape, f"{blk_prefix}.{gname}: got {arr.shape}, expected {exp_shape}"
        put_quantized(out, f"{mlx_prefix}.{mname}", arr, bits=bits, group_size=group_size)


def convert_linear_attn(dq: GGMLDequantizer, out: dict[str, mx.array], blk_prefix: str, mlx_prefix: str,
                        *, bits: int, group_size: int) -> None:
    """Convert GatedDeltaNet linear attention block.

    CRITICAL LAYOUT CONVERSION (GGUF -> HF/MLX/tensorfold):
      llama.cpp ggml_gated_delta_net pairs value head vh in [0..31] with key head (vh % 16) -> [2, 16] tiled order.
      HF / mlx_lm / tensorfold pairs value head vh in [0..31] with key head (vh // 2) -> [16, 2] interleaved order.
      Permuting all 32-value-head tensors by perm32 = [0, 16, 1, 17, ..., 15, 31] restores exact mathematical parity!
    """
    perm32 = np.arange(32, dtype=np.int64).reshape(2, 16).T.reshape(32)

    qkvz = dq.read_f32(f"{blk_prefix}.attn_qkv_gate.weight")  # (12288, 2048)
    assert qkvz.shape == (12288, 2048)
    # Rows [0:4096] = Q(2048)+K(2048) (16 heads each, unchanged); [4096:8192] = V (32x128); [8192:12288] = Z (32x128)
    v_w = qkvz[4096:8192].reshape(32, 128, 2048)[perm32].reshape(4096, 2048)
    z_w = qkvz[8192:12288].reshape(32, 128, 2048)[perm32].reshape(4096, 2048)
    qkv_fixed = np.concatenate([qkvz[:4096], v_w], axis=0)
    put_quantized(out, f"{mlx_prefix}.in_proj_qkv", qkv_fixed, bits=bits, group_size=group_size)
    put_quantized(out, f"{mlx_prefix}.in_proj_z", z_w, bits=bits, group_size=group_size)

    ba = dq.read_f32(f"{blk_prefix}.ssm_beta_alpha.weight")  # (64, 2048)
    assert ba.shape == (64, 2048)
    put_quantized(out, f"{mlx_prefix}.in_proj_b", ba[:32][perm32], bits=bits, group_size=group_size)
    put_quantized(out, f"{mlx_prefix}.in_proj_a", ba[32:][perm32], bits=bits, group_size=group_size)

    conv = dq.read_f32(f"{blk_prefix}.ssm_conv1d.weight")  # (8192, 4)
    assert conv.shape == (8192, 4)
    conv_v = conv[4096:8192].reshape(32, 128, 4)[perm32].reshape(4096, 4)
    conv_fixed = np.concatenate([conv[:4096], conv_v], axis=0)
    out[f"{mlx_prefix}.conv1d.weight"] = to_bf16(conv_fixed.reshape(8192, 4, 1))

    # GGUF ssm_a stores -exp(A_log) < 0; tensorfold uses A_log -> -exp(A_log)
    ssm_a = dq.read_f32(f"{blk_prefix}.ssm_a")[perm32]  # (32,)
    assert ssm_a.shape == (32,) and (ssm_a < 0).all(), f"Expected negative ssm_a, got min={ssm_a.min()}, max={ssm_a.max()}"
    out[f"{mlx_prefix}.A_log"] = to_f32(np.log(-ssm_a.astype(np.float64)).astype(np.float32))

    dt_bias = dq.read_f32(f"{blk_prefix}.ssm_dt.bias")[perm32]  # (32,)
    assert dt_bias.shape == (32,)
    out[f"{mlx_prefix}.dt_bias"] = to_f32(dt_bias)

    # GatedRMSNorm uses weight directly (NO +1 offset!)
    ssm_norm = dq.read_f32(f"{blk_prefix}.ssm_norm.weight")  # (128,)
    assert ssm_norm.shape == (128,)
    out[f"{mlx_prefix}.norm.weight"] = to_bf16(ssm_norm)

    ssm_out = dq.read_f32(f"{blk_prefix}.ssm_out.weight")  # (2048, 4096)
    assert ssm_out.shape == (2048, 4096)
    ssm_out_fixed = ssm_out.reshape(2048, 32, 128)[:, perm32, :].reshape(2048, 4096)
    put_quantized(out, f"{mlx_prefix}.out_proj", ssm_out_fixed, bits=bits, group_size=group_size)


def convert_sparse_attn(dq: GGMLDequantizer, out: dict[str, mx.array], blk_prefix: str, mlx_prefix: str,
                        *, bits: int, group_size: int) -> None:
    """Convert SparseAttention + Indexer block."""
    q = dq.read_f32(f"{blk_prefix}.attn_q.weight")       # (8192, 2048) interleaved [q(256), gate(256)] x 16
    k = dq.read_f32(f"{blk_prefix}.attn_k.weight")       # (512, 2048)
    v = dq.read_f32(f"{blk_prefix}.attn_v.weight")       # (512, 2048)
    o = dq.read_f32(f"{blk_prefix}.attn_output.weight")  # (2048, 4096)
    assert q.shape == (8192, 2048) and k.shape == (512, 2048) and v.shape == (512, 2048) and o.shape == (2048, 4096)
    put_quantized(out, f"{mlx_prefix}.q_proj", q, bits=bits, group_size=group_size)
    put_quantized(out, f"{mlx_prefix}.k_proj", k, bits=bits, group_size=group_size)
    put_quantized(out, f"{mlx_prefix}.v_proj", v, bits=bits, group_size=group_size)
    put_quantized(out, f"{mlx_prefix}.o_proj", o, bits=bits, group_size=group_size)

    out[f"{mlx_prefix}.q_norm.weight"] = centered_norm(dq.read_f32(f"{blk_prefix}.attn_q_norm.weight"))
    out[f"{mlx_prefix}.k_norm.weight"] = centered_norm(dq.read_f32(f"{blk_prefix}.attn_k_norm.weight"))

    iq = dq.read_f32(f"{blk_prefix}.indexer.q_proj.weight")  # (512, 2048)
    ik = dq.read_f32(f"{blk_prefix}.indexer.k_proj.weight")  # (128, 2048)
    assert iq.shape == (512, 2048) and ik.shape == (128, 2048)
    iqk = np.concatenate([iq, ik], axis=0)  # (640, 2048)
    put_quantized(out, f"{mlx_prefix}.indexer.index_qk_proj", iqk, bits=bits, group_size=group_size)
    out[f"{mlx_prefix}.indexer.q_layernorm.weight"] = centered_norm(dq.read_f32(f"{blk_prefix}.indexer.q_norm.weight"))
    out[f"{mlx_prefix}.indexer.k_layernorm.weight"] = centered_norm(dq.read_f32(f"{blk_prefix}.indexer.k_norm.weight"))


def convert_decoder_layer(dq: GGMLDequantizer, out: dict[str, mx.array], blk_idx: int, mlx_layer_prefix: str,
                          is_linear: bool, has_ple: bool, kv: dict[str, Any], *, bits: int, group_size: int) -> None:
    blk_prefix = f"blk.{blk_idx}"
    convert_hc(dq, out, blk_prefix, f"{mlx_layer_prefix}.attn_hyper_connection", "attn", bits=bits, group_size=group_size)
    convert_hc(dq, out, blk_prefix, f"{mlx_layer_prefix}.mlp_hyper_connection", "ffn", bits=bits, group_size=group_size)
    if is_linear:
        convert_linear_attn(dq, out, blk_prefix, f"{mlx_layer_prefix}.linear_attn", bits=bits, group_size=group_size)
    else:
        convert_sparse_attn(dq, out, blk_prefix, f"{mlx_layer_prefix}.self_attn", bits=bits, group_size=group_size)
    convert_moe(dq, out, blk_prefix, f"{mlx_layer_prefix}.mlp", bits=bits, group_size=group_size)
    if has_ple:
        ple_p = f"{mlx_layer_prefix}.ple"
        put_quantized(out, f"{ple_p}.key_proj", dq.read_f32(f"{blk_prefix}.ple_key.weight"), bits=bits, group_size=group_size)
        put_quantized(out, f"{ple_p}.value_proj", dq.read_f32(f"{blk_prefix}.ple_value.weight"), bits=bits, group_size=group_size)
        out[f"{ple_p}.norm_key.weight"] = centered_norm(dq.read_f32(f"{blk_prefix}.ple_norm_key.weight"))
        out[f"{ple_p}.norm_query.weight"] = centered_norm(dq.read_f32(f"{blk_prefix}.ple_norm_query.weight"))
        out[f"{ple_p}.norm_conv.weight"] = centered_norm(dq.read_f32(f"{blk_prefix}.ple_norm_conv.weight"))
        pconv = dq.read_f32(f"{blk_prefix}.ple_conv1d.weight")  # (8192, 4)
        assert pconv.shape == (8192, 4)
        out[f"{ple_p}.conv1d.weight"] = to_bf16(pconv.reshape(8192, 4, 1))
        # Include exact PLE hash constants for load-time assertion in tensorfold model.py
        out[f"{ple_p}.ple_embedding.layer_multipliers"] = mx.array(np.array(kv["qwen4exp.ple.layer_multipliers"], dtype=np.int64))
        out[f"{ple_p}.ple_embedding.ngram_heads_vocab_sizes"] = mx.array(np.array(kv["qwen4exp.ple.head_vocab_sizes"], dtype=np.int64))
        out[f"{ple_p}.ple_embedding.ngram_heads_offsets"] = mx.array(np.array(kv["qwen4exp.ple.head_offsets"], dtype=np.int64))


def save_shard(tensors: dict[str, mx.array], out_dir: Path, shard_idx: int, total_shards: int,
               weight_map: dict[str, str]) -> int:
    fname = f"model-{shard_idx:05d}-of-{total_shards:05d}.safetensors"
    fpath = out_dir / fname
    mx.save_safetensors(str(fpath), tensors, metadata={"format": "mlx"})
    size = fpath.stat().st_size
    for k in tensors:
        weight_map[k] = fname
    return size


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert Qwen4-35B-A3B GGUF to tensorfold MLX affine checkpoint")
    ap.add_argument("--gguf", type=Path, default=DEFAULT_GGUF)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=32)
    ap.add_argument("--lm-head-bits", type=int, default=None, help="Override bits for lm_head (default: --bits)")
    ap.add_argument("--embed-bits", type=int, default=None, help="Override bits for embed_tokens (default: --bits)")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--metadata-only", action="store_true", help="Only write config/tokenizer files")
    ap.add_argument("--layers-only", action="store_true", help="Rewrite only shards 1..8 (decoder layers 0..39), preserving shard 9 & PLE shards 10..17")
    args = ap.parse_args()

    t_start = time.perf_counter()
    print(f"[convert] Parsing GGUF header: {args.gguf}", flush=True)
    kv, tmap, data_offset = parse_gguf(args.gguf)
    print(f"[convert] Parsed {len(tmap)} tensors, {len(kv)} KV entries, data_offset={data_offset}", flush=True)

    config = build_config(kv, bits=args.bits, group_size=args.group_size,
                          lm_head_bits=args.lm_head_bits, embed_bits=args.embed_bits)
    export_tokenizer_and_configs(kv, args.out, config)
    if args.metadata_only:
        print(f"[convert] --metadata-only complete in {time.perf_counter() - t_start:.2f}s", flush=True)
        return

    # Clean stale safetensors files in output directory if re-running full conversion
    if not args.layers_only:
        for old in args.out.glob("model*.safetensors*"):
            old.unlink()

    dq = GGMLDequantizer(args.gguf, tmap, data_offset, threads=args.threads)
    weight_map: dict[str, str] = {}
    total_bytes = 0
    if args.layers_only and (args.out / "model.safetensors.index.json").exists():
        old_idx = json.loads((args.out / "model.safetensors.index.json").read_text())
        weight_map = dict(old_idx["weight_map"])

    # Shard plan:
    #   Shards  1..8  (8 files): decoder layers 0..39 (5 layers per shard, ~2.6 GB each)
    #   Shard   9     (1 file):  embed_tokens, lm_head, hyper_connection_mixer, and MTP head (blk.40) (~1.3 GB)
    #   Shards 10..17 (8 files): PLE n-gram table (16 shards per file, 128 shards total, ~1.6 GB each)
    total_shards = 17
    layer_types = config["layer_types"]
    ple_zero_indexed = {i - 1 for i in config["ple_layer_ids"]}
    lm_bits = args.lm_head_bits or args.bits
    emb_bits = args.embed_bits or args.bits

    try:
        # 1. Main 40 decoder layers (shards 1..8)
        for s in range(8):
            ts = time.perf_counter()
            tensors: dict[str, mx.array] = {}
            for layer_idx in range(s * 5, (s + 1) * 5):
                is_linear = (layer_types[layer_idx] == "linear_attention")
                has_ple = (layer_idx in ple_zero_indexed)
                convert_decoder_layer(
                    dq, tensors, layer_idx, f"language_model.model.layers.{layer_idx}",
                    is_linear=is_linear, has_ple=has_ple, kv=kv,
                    bits=args.bits, group_size=args.group_size,
                )
            sz = save_shard(tensors, args.out, s + 1, total_shards, weight_map)
            total_bytes += sz
            print(f"[shard {s+1:2d}/{total_shards}] layers {s*5:2d}..{s*5+4:2d} -> {sz / 1e9:.2f} GB ({time.perf_counter() - ts:.1f}s)", flush=True)
            del tensors

        if args.layers_only:
            total_bytes = sum(p.stat().st_size for p in args.out.glob("model-*.safetensors"))
            index = {"metadata": {"total_size": total_bytes}, "weight_map": weight_map}
            (args.out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")
            print(f"[done] Rewrote shards 1..8 (--layers-only) in {time.perf_counter() - t_start:.1f}s (total {total_bytes / 1e9:.2f} GB)", flush=True)
            return

        # 2. Non-layer weights + MTP block (shard 9)
        ts = time.perf_counter()
        tensors = {}
        put_quantized(tensors, "language_model.model.embed_tokens", dq.read_f32("token_embd.weight"),
                      bits=emb_bits, group_size=args.group_size)
        put_quantized(tensors, "language_model.lm_head", dq.read_f32("output.weight"),
                      bits=lm_bits, group_size=args.group_size)
        tensors["language_model.model.hyper_connection_mixer.hc_norm.weight"] = centered_norm(
            dq.read_f32("output_hc_norm.weight")
        )
        put_quantized(tensors, "language_model.model.hyper_connection_mixer.input_mix_weight_down",
                      dq.read_f32("output_hc_down.weight"), bits=args.bits, group_size=args.group_size)
        put_quantized(tensors, "language_model.model.hyper_connection_mixer.input_mix_weight_up",
                      dq.read_f32("output_hc_up.weight"), bits=args.bits, group_size=args.group_size)

        # MTP head (blk.40 -> language_model.mtp.*)
        tensors["language_model.mtp.pre_fc_norm_embedding.weight"] = centered_norm(
            dq.read_f32("blk.40.nextn.enorm.weight")
        )
        tensors["language_model.mtp.pre_fc_norm_hidden.weight"] = centered_norm(
            dq.read_f32("blk.40.nextn.hnorm.weight")
        )
        eh = dq.read_f32("blk.40.nextn.eh_proj.weight")  # (2048, 4096)
        assert eh.shape == (2048, 4096)
        # Verified from libllama.dylib graph_mtpC2: concat(enorm, hnorm) -> [:, :2048]=embedding, [:, 2048:]=hidden
        put_quantized(tensors, "language_model.mtp.fc_embedding", eh[:, :2048], bits=args.bits, group_size=args.group_size)
        put_quantized(tensors, "language_model.mtp.fc_hidden", eh[:, 2048:], bits=args.bits, group_size=args.group_size)

        tensors["language_model.mtp.hyper_connection_mixer.hc_norm.weight"] = centered_norm(
            dq.read_f32("blk.40.nextn.hc_head_norm.weight")
        )
        put_quantized(tensors, "language_model.mtp.hyper_connection_mixer.input_mix_weight_down",
                      dq.read_f32("blk.40.nextn.hc_head_down.weight"), bits=args.bits, group_size=args.group_size)
        put_quantized(tensors, "language_model.mtp.hyper_connection_mixer.input_mix_weight_up",
                      dq.read_f32("blk.40.nextn.hc_head_up.weight"), bits=args.bits, group_size=args.group_size)

        convert_decoder_layer(
            dq, tensors, 40, "language_model.mtp.layers.0",
            is_linear=False, has_ple=False, kv=kv,
            bits=args.bits, group_size=args.group_size,
        )
        sz = save_shard(tensors, args.out, 9, total_shards, weight_map)
        total_bytes += sz
        print(f"[shard  9/{total_shards}] embed + lm_head + mixer + MTP -> {sz / 1e9:.2f} GB ({time.perf_counter() - ts:.1f}s)", flush=True)
        del tensors

        # 3. PLE / Engram n-gram table (160,003,584 x 128 -> 128 shards across files 10..17)
        ple_dims = tmap["per_layer_token_embd.weight"][0]
        assert ple_dims == (128, 160003584), f"Unexpected PLE table dims: {ple_dims}"
        n_ple_shards = config["split_ngram_parts"]
        assert n_ple_shards == 128
        rows_per_shard, rem = divmod(ple_dims[1], n_ple_shards)
        assert rem == 0 and rows_per_shard == 1250028

        ple_prefix = f"language_model.model.layers.{config['ple_layer_ids'][0] - 1}.ple.ple_embedding.ngram_embedding"
        for f_idx in range(8):
            ts = time.perf_counter()
            tensors = {}
            for local_i in range(16):
                sh = f_idx * 16 + local_i
                arr = dq.read_q5_0_rows("per_layer_token_embd.weight", sh * rows_per_shard, rows_per_shard)
                put_quantized(tensors, f"{ple_prefix}.shard_{sh}", arr, bits=args.bits, group_size=args.group_size)
                del arr
            sz = save_shard(tensors, args.out, 10 + f_idx, total_shards, weight_map)
            total_bytes += sz
            print(f"[shard {10 + f_idx:2d}/{total_shards}] PLE shards {f_idx*16:3d}..{f_idx*16+15:3d} -> {sz / 1e9:.2f} GB ({time.perf_counter() - ts:.1f}s)", flush=True)
            del tensors

        # Verify 100% GGUF tensor coverage!
        unconsumed = set(tmap.keys()) - dq.consumed
        if unconsumed:
            raise RuntimeError(f"Unconsumed GGUF tensors ({len(unconsumed)}): {sorted(unconsumed)[:10]}")
        print(f"[verify] 100% GGUF tensor coverage: {len(dq.consumed)}/{len(tmap)} tensors converted!", flush=True)

        # Write model.safetensors.index.json
        index = {
            "metadata": {"total_size": total_bytes},
            "weight_map": weight_map,
        }
        (args.out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")
        print(f"[done] Converted to {args.out} ({total_bytes / 1e9:.2f} GB total, {len(weight_map)} MLX tensors) in {time.perf_counter() - t_start:.1f}s", flush=True)
    finally:
        dq.close()


if __name__ == "__main__":
    main()
