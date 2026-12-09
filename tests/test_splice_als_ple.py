#!/usr/bin/env python3
"""CPU-only unit tests for scripts/splice_als_ple.py (zero GPU memory / zero GPU lock)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import numpy as np

# Guarantee zero Metal GPU usage across the entire test suite.
mx.set_default_device(mx.cpu)
os.environ["TF_FLASH_FUSED"] = "0"
os.environ["TF_NGRAM_HOST"] = "0"

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "engine"))

import splice_als_ple as sp  # noqa: E402


def _make_mini_tokenizer(out_dir: Path, vocab_size: int = 256) -> None:
    """Write minimal valid tokenizer.json & tokenizer_config.json for offline CPU load tests."""
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {f"tok_{i}": i for i in range(vocab_size - 3)}
    vocab["<|endoftext|>"] = vocab_size - 3
    vocab["<|im_start|>"] = vocab_size - 2
    vocab["<|im_end|>"] = vocab_size - 1
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(out_dir / "tokenizer.json"))
    (out_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "Qwen2TokenizerFast",
                "eos_token": "<|endoftext|>",
                "pad_token": "<|endoftext|>",
                "bos_token": None,
                "unk_token": None,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _mini_base_config(
    *,
    vocab_size: int = 256,
    hidden_size: int = 64,
    num_layers: int = 4,
    n_experts: int = 4,
    ple_embed_dim: int = 256,
    ngram_size: int = 3,
    heads_per_ngram: int = 2,
    ngram_base: int = 64,
    divisor: int = 16,
    split_parts: int = 8,
    group_size: int = 32,
) -> dict:
    return {
        "model_type": "qwen4_exp",
        "architectures": ["Qwen4ExpForCausalLM"],
        "hidden_size": hidden_size,
        "num_hidden_layers": num_layers,
        "layer_types": ["linear_attention" if i < num_layers - 1 else "full_attention" for i in range(num_layers)],
        "vocab_size": vocab_size,
        "max_position_embeddings": 1024,
        "rms_norm_eps": 1e-6,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 0.5},
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "linear_conv_kernel_dim": 4,
        "output_gate_type": "sigmoid",
        "num_experts": n_experts,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 64,
        "shared_expert_intermediate_size": 64,
        "hc_count": 2,
        "hc_lowrank": 64,
        "indexer_n_heads": 2,
        "indexer_head_dim": 32,
        "indexer_budget": 128,
        "indexer_compress_ratio": 4,
        "ple_layer_ids": [2],
        "ple_embed_dim": ple_embed_dim,
        "ple_conv_kernel_size": 4,
        "ngram_size": ngram_size,
        "heads_per_ngram": heads_per_ngram,
        "ngram_vocab_size_base": ngram_base,
        "make_ngram_vocab_size_divisible_by": divisor,
        "split_ngram_parts": split_parts,
        "seed": 1234,
        "eos_token_id": [vocab_size - 3, vocab_size - 1],
        "pad_token_id": vocab_size - 3,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "quantization": {"group_size": group_size, "bits": 4, "mode": "affine"},
        "quantization_config": {"group_size": group_size, "bits": 4, "mode": "affine"},
    }


def _rand_f32(rng: np.random.Generator, shape: tuple[int, ...], scale: float = 0.05) -> np.ndarray:
    return (rng.standard_normal(shape) * scale).astype(np.float32)


def _quant_entry(rng: np.random.Generator, shape: tuple[int, ...], bits: int, gs: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    f32 = _rand_f32(rng, shape, 0.08)
    return sp.quantize_affine_cpu(f32, "F32", bits=bits, group_size=gs)


def _build_mini_tensorfold_ckpt(
    ckpt_dir: Path,
    *,
    ple_bits: int = 4,
    ple_gs: int = 32,
    include_mtp: bool = True,
    seed: int = 7,
) -> tuple[dict, sp.PLEGeometry]:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    _make_mini_tokenizer(ckpt_dir)
    cfg = _mini_base_config(group_size=32)
    geom = sp.derive_ple_geometry(cfg)
    rng = np.random.default_rng(seed)
    lib = sp.ensure_quant_lib()

    q_override = {"bits": ple_bits, "group_size": ple_gs, "mode": "affine"}
    for qk in ("quantization", "quantization_config"):
        for sh in range(geom.split_ngram_parts):
            cfg[qk][f"model.layers.{geom.ple_layer_0}.ple.ple_embedding.ngram_embedding.shards.{sh}"] = dict(q_override)
    (ckpt_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    def _put_q(t: dict, prefix: str, shape: tuple[int, ...], bits: int = 4, gs: int = 32) -> None:
        w, sc, bi = _quant_entry(rng, shape, bits, gs)
        t[f"{prefix}.weight"] = ("U32", w)
        t[f"{prefix}.scales"] = ("BF16", sc)
        t[f"{prefix}.biases"] = ("BF16", bi)

    def _add_decoder_layer(t: dict, prefix: str, is_linear: bool, has_ple: bool) -> None:
        D = cfg["hidden_size"]
        S = cfg["hc_count"]
        LR = cfg["hc_lowrank"]
        for hc in ("attn_hyper_connection", "mlp_hyper_connection"):
            t[f"{prefix}.{hc}.hc_norm.weight"] = ("F32", _rand_f32(rng, (S * D,), 0.01))
            _put_q(t, f"{prefix}.{hc}.input_mix_weight_down", (LR, S * D))
            _put_q(t, f"{prefix}.{hc}.block_inject_weight", (S, S * D))
            _put_q(t, f"{prefix}.{hc}.input_mix_weight_up", (S * D, LR))
        if is_linear:
            _put_q(t, f"{prefix}.linear_attn.in_proj_qkv", (128, D))
            _put_q(t, f"{prefix}.linear_attn.in_proj_z", (64, D))
            _put_q(t, f"{prefix}.linear_attn.in_proj_b", (4, D))
            _put_q(t, f"{prefix}.linear_attn.in_proj_a", (4, D))
            t[f"{prefix}.linear_attn.conv1d.weight"] = ("BF16", sp.f32_to_bf16_u16(_rand_f32(rng, (128, 4, 1))))
            t[f"{prefix}.linear_attn.A_log"] = ("F32", np.full((4,), 0.5, dtype=np.float32))
            t[f"{prefix}.linear_attn.dt_bias"] = ("F32", np.full((4,), -1.0, dtype=np.float32))
            t[f"{prefix}.linear_attn.norm.weight"] = ("BF16", sp.f32_to_bf16_u16(np.ones((16,), dtype=np.float32)))
            _put_q(t, f"{prefix}.linear_attn.out_proj", (D, 64))
        else:
            _put_q(t, f"{prefix}.self_attn.q_proj", (128, D))
            _put_q(t, f"{prefix}.self_attn.k_proj", (32, D))
            _put_q(t, f"{prefix}.self_attn.v_proj", (32, D))
            _put_q(t, f"{prefix}.self_attn.o_proj", (D, 64))
            t[f"{prefix}.self_attn.q_norm.weight"] = ("F32", _rand_f32(rng, (32,), 0.01))
            t[f"{prefix}.self_attn.k_norm.weight"] = ("F32", _rand_f32(rng, (32,), 0.01))
            _put_q(t, f"{prefix}.self_attn.indexer.index_qk_proj", (96, D))
            t[f"{prefix}.self_attn.indexer.q_layernorm.weight"] = ("F32", _rand_f32(rng, (32,), 0.01))
            t[f"{prefix}.self_attn.indexer.k_layernorm.weight"] = ("F32", _rand_f32(rng, (32,), 0.01))
        E, I = cfg["num_experts"], cfg["moe_intermediate_size"]
        t[f"{prefix}.mlp.gate.weight"] = ("BF16", sp.f32_to_bf16_u16(_rand_f32(rng, (E, D))))
        t[f"{prefix}.mlp.shared_expert_gate.weight"] = ("BF16", sp.f32_to_bf16_u16(_rand_f32(rng, (1, D))))
        _put_q(t, f"{prefix}.mlp.switch_mlp.gate_proj", (E, I, D))
        _put_q(t, f"{prefix}.mlp.switch_mlp.up_proj", (E, I, D))
        _put_q(t, f"{prefix}.mlp.switch_mlp.down_proj", (E, D, I))
        _put_q(t, f"{prefix}.mlp.shared_expert.gate_proj", (I, D))
        _put_q(t, f"{prefix}.mlp.shared_expert.up_proj", (I, D))
        _put_q(t, f"{prefix}.mlp.shared_expert.down_proj", (D, I))
        if has_ple:
            pp = f"{prefix}.ple"
            _put_q(t, f"{pp}.key_proj", (S * D, cfg["ple_embed_dim"]))
            _put_q(t, f"{pp}.value_proj", (D, cfg["ple_embed_dim"]))
            t[f"{pp}.norm_key.weight"] = ("F32", _rand_f32(rng, (S * D,), 0.01))
            t[f"{pp}.norm_query.weight"] = ("F32", _rand_f32(rng, (S * D,), 0.01))
            t[f"{pp}.norm_conv.weight"] = ("F32", _rand_f32(rng, (S * D,), 0.01))
            t[f"{pp}.conv1d.weight"] = ("BF16", sp.f32_to_bf16_u16(_rand_f32(rng, (S * D, 4, 1))))
            t[f"{pp}.ple_embedding.layer_multipliers"] = ("I64", np.array(geom.layer_multipliers, dtype=np.int64))
            t[f"{pp}.ple_embedding.ngram_heads_vocab_sizes"] = ("I64", np.array(geom.head_vocab_sizes, dtype=np.int64))
            t[f"{pp}.ple_embedding.ngram_heads_offsets"] = ("I64", np.array(geom.head_offsets, dtype=np.int64))

    total_files = 6
    weight_map: dict[str, str] = {}
    total_size = 0

    for i in range(cfg["num_hidden_layers"]):
        t: dict[str, tuple[str, np.ndarray]] = {}
        _add_decoder_layer(
            t,
            f"language_model.model.layers.{i}",
            is_linear=(cfg["layer_types"][i] == "linear_attention"),
            has_ple=(i == geom.ple_layer_0),
        )
        fname = f"model-{i + 1:05d}-of-{total_files:05d}.safetensors"
        total_size += sp.save_safetensors_raw(ckpt_dir / fname, t)
        for k in t:
            weight_map[k] = fname

    t5: dict[str, tuple[str, np.ndarray]] = {}
    D = cfg["hidden_size"]
    S = cfg["hc_count"]
    LR = cfg["hc_lowrank"]
    _put_q(t5, "language_model.model.embed_tokens", (cfg["vocab_size"], D))
    _put_q(t5, "language_model.lm_head", (cfg["vocab_size"], D))
    t5["language_model.model.hyper_connection_mixer.hc_norm.weight"] = ("F32", _rand_f32(rng, (S * D,), 0.01))
    _put_q(t5, "language_model.model.hyper_connection_mixer.input_mix_weight_down", (LR, S * D))
    _put_q(t5, "language_model.model.hyper_connection_mixer.input_mix_weight_up", (S * D, LR))
    if include_mtp:
        t5["language_model.mtp.pre_fc_norm_embedding.weight"] = ("F32", _rand_f32(rng, (D,), 0.01))
        t5["language_model.mtp.pre_fc_norm_hidden.weight"] = ("F32", _rand_f32(rng, (S * D,), 0.01))
        _put_q(t5, "language_model.mtp.fc_embedding", (D, D))
        _put_q(t5, "language_model.mtp.fc_hidden", (D, D))
        t5["language_model.mtp.hyper_connection_mixer.hc_norm.weight"] = ("F32", _rand_f32(rng, (S * D,), 0.01))
        _put_q(t5, "language_model.mtp.hyper_connection_mixer.input_mix_weight_down", (LR, S * D))
        _put_q(t5, "language_model.mtp.hyper_connection_mixer.input_mix_weight_up", (S * D, LR))
        _add_decoder_layer(t5, "language_model.mtp.layers.0", is_linear=False, has_ple=False)
    fname5 = f"model-{5:05d}-of-{total_files:05d}.safetensors"
    total_size += sp.save_safetensors_raw(ckpt_dir / fname5, t5)
    for k in t5:
        weight_map[k] = fname5

    t6: dict[str, tuple[str, np.ndarray]] = {}
    ple_prefix = f"language_model.model.layers.{geom.ple_layer_0}.ple.ple_embedding.ngram_embedding"
    for sh in range(geom.split_ngram_parts):
        rows = geom.shard_rows[sh]
        f32 = rng.standard_normal((rows, geom.dims)).astype(np.float32) * 0.25
        wq, sc, bi = sp.quantize_ple_rows_als(
            lib, f32, bits=ple_bits, group_size=ple_gs, method="als" if ple_bits == 2 else "minmax"
        )
        t6[f"{ple_prefix}.shard_{sh}.weight"] = ("U32", wq)
        t6[f"{ple_prefix}.shard_{sh}.scales"] = ("BF16", sc)
        t6[f"{ple_prefix}.shard_{sh}.biases"] = ("BF16", bi)
    fname6 = f"model-{6:05d}-of-{total_files:05d}.safetensors"
    total_size += sp.save_safetensors_raw(ckpt_dir / fname6, t6)
    for k in t6:
        weight_map[k] = fname6

    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map}, indent=2) + "\n",
        encoding="utf-8",
    )
    return cfg, geom


def _build_mini_mlx_lm_ckpt(ckpt_dir: Path, *, seed: int = 11) -> tuple[dict, sp.PLEGeometry]:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    _make_mini_tokenizer(ckpt_dir)
    base = _mini_base_config(group_size=64)
    geom = sp.derive_ple_geometry(base)
    eos_ple = base["eos_token_id"][0]
    eos_extra = base["eos_token_id"][1]
    text_cfg = {k: v for k, v in base.items() if k not in ("quantization", "quantization_config", "architectures", "torch_dtype")}
    text_cfg["model_type"] = "qwen4_moe_text"
    text_cfg["eos_token_id"] = eos_ple
    text_cfg["pad_token_id"] = None
    text_cfg.pop("seed", None)
    cfg = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "eos_token_id": [eos_extra, eos_ple],  # Reversed top-level order matching mlx-community
        "image_token_id": 248056,
        "language_model_only": False,
        "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
        "quantization_config": {"group_size": 64, "bits": 4, "mode": "affine"},
        "text_config": text_cfg,
        "tie_word_embeddings": False,
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    rng = np.random.default_rng(seed)

    def _put_q(t: dict, prefix: str, shape: tuple[int, ...]) -> None:
        w, sc, bi = _quant_entry(rng, shape, 4, 64)
        t[f"{prefix}.weight"] = ("U32", w)
        t[f"{prefix}.scales"] = ("BF16", sc)
        t[f"{prefix}.biases"] = ("BF16", bi)

    D = base["hidden_size"]
    S = base["hc_count"]
    LR = base["hc_lowrank"]
    E, I = base["num_experts"], base["moe_intermediate_size"]

    t1: dict[str, tuple[str, np.ndarray]] = {}
    for i in range(base["num_hidden_layers"]):
        lp = f"model.layers.{i}"
        for hc in ("attn_hyper_connection", "mlp_hyper_connection"):
            # around_one BF16 norms
            t1[f"{lp}.{hc}.hc_norm.weight"] = ("BF16", sp.f32_to_bf16_u16(1.0 + _rand_f32(rng, (S * D,), 0.01)))
            _put_q(t1, f"{lp}.{hc}.input_mix_weight_down", (LR + S, S * D))
            _put_q(t1, f"{lp}.{hc}.input_mix_weight_up", (S * D, LR))
        if base["layer_types"][i] == "linear_attention":
            _put_q(t1, f"{lp}.linear_attn.in_proj_qkv", (128, D))
            _put_q(t1, f"{lp}.linear_attn.in_proj_z", (64, D))
            _put_q(t1, f"{lp}.linear_attn.in_proj_b", (4, D))
            _put_q(t1, f"{lp}.linear_attn.in_proj_a", (4, D))
            t1[f"{lp}.linear_attn.conv1d.weight"] = ("BF16", sp.f32_to_bf16_u16(_rand_f32(rng, (128, 4, 1))))
            t1[f"{lp}.linear_attn.A_log"] = ("BF16", sp.f32_to_bf16_u16(np.full((4,), 0.5, dtype=np.float32)))
            t1[f"{lp}.linear_attn.dt_bias"] = ("BF16", sp.f32_to_bf16_u16(np.full((4,), -1.0, dtype=np.float32)))
            t1[f"{lp}.linear_attn.norm.weight"] = ("BF16", sp.f32_to_bf16_u16(np.ones((16,), dtype=np.float32)))
            _put_q(t1, f"{lp}.linear_attn.out_proj", (D, 64))
        else:
            _put_q(t1, f"{lp}.self_attn.q_proj", (128, D))
            _put_q(t1, f"{lp}.self_attn.k_proj", (32, D))
            _put_q(t1, f"{lp}.self_attn.v_proj", (32, D))
            _put_q(t1, f"{lp}.self_attn.o_proj", (D, 64))
            t1[f"{lp}.self_attn.q_norm.weight"] = ("BF16", sp.f32_to_bf16_u16(1.0 + _rand_f32(rng, (32,), 0.01)))
            t1[f"{lp}.self_attn.k_norm.weight"] = ("BF16", sp.f32_to_bf16_u16(1.0 + _rand_f32(rng, (32,), 0.01)))
            _put_q(t1, f"{lp}.self_attn.indexer.index_qk_proj", (96, D))
            t1[f"{lp}.self_attn.indexer.q_layernorm.weight"] = ("BF16", sp.f32_to_bf16_u16(1.0 + _rand_f32(rng, (32,), 0.01)))
            t1[f"{lp}.self_attn.indexer.k_layernorm.weight"] = ("BF16", sp.f32_to_bf16_u16(1.0 + _rand_f32(rng, (32,), 0.01)))
        t1[f"{lp}.mlp.gate.weight"] = ("BF16", sp.f32_to_bf16_u16(_rand_f32(rng, (E, D))))
        _put_q(t1, f"{lp}.mlp.shared_expert_gate", (1, D))
        _put_q(t1, f"{lp}.mlp.switch_mlp.gate_proj", (E, I, D))
        _put_q(t1, f"{lp}.mlp.switch_mlp.up_proj", (E, I, D))
        _put_q(t1, f"{lp}.mlp.switch_mlp.down_proj", (E, D, I))
        _put_q(t1, f"{lp}.mlp.shared_expert.gate_proj", (I, D))
        _put_q(t1, f"{lp}.mlp.shared_expert.up_proj", (I, D))
        _put_q(t1, f"{lp}.mlp.shared_expert.down_proj", (D, I))
        if i == geom.ple_layer_0:
            pp = f"{lp}.ple"
            _put_q(t1, f"{pp}.key_proj", (S * D, cfg["text_config"]["ple_embed_dim"]))
            _put_q(t1, f"{pp}.value_proj", (D, cfg["text_config"]["ple_embed_dim"]))
            t1[f"{pp}.norm_key.weight"] = ("BF16", sp.f32_to_bf16_u16(1.0 + _rand_f32(rng, (S * D,), 0.01)))
            t1[f"{pp}.norm_query.weight"] = ("BF16", sp.f32_to_bf16_u16(1.0 + _rand_f32(rng, (S * D,), 0.01)))
            t1[f"{pp}.norm_conv.weight"] = ("BF16", sp.f32_to_bf16_u16(1.0 + _rand_f32(rng, (S * D,), 0.01)))
            t1[f"{pp}.conv1d.weight"] = ("BF16", sp.f32_to_bf16_u16(_rand_f32(rng, (S * D, 4, 1))))

    _put_q(t1, "model.embed_tokens", (base["vocab_size"], D))
    _put_q(t1, "lm_head", (base["vocab_size"], D))
    t1["model.hyper_connection_mixer.hc_norm.weight"] = ("BF16", sp.f32_to_bf16_u16(1.0 + _rand_f32(rng, (S * D,), 0.01)))
    _put_q(t1, "model.hyper_connection_mixer.input_mix_weight_down", (LR, S * D))
    _put_q(t1, "model.hyper_connection_mixer.input_mix_weight_up", (S * D, LR))

    t2: dict[str, tuple[str, np.ndarray]] = {}
    head_prefix = f"model.layers.{geom.ple_layer_0}.ple.ple_embedding.ngram_embedding"
    for h, sz in enumerate(geom.head_vocab_sizes):
        _put_q(t2, f"{head_prefix}.{h}", (sz, geom.dims))

    s1 = sp.save_safetensors_raw(ckpt_dir / "model-00001-of-00002.safetensors", t1)
    s2 = sp.save_safetensors_raw(ckpt_dir / "model-00002-of-00002.safetensors", t2)
    wm = {k: "model-00001-of-00002.safetensors" for k in t1}
    wm.update({k: "model-00002-of-00002.safetensors" for k in t2})
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": s1 + s2}, "weight_map": wm}, indent=2) + "\n",
        encoding="utf-8",
    )
    return cfg, geom


def _build_mini_hf_bf16_ckpt(ckpt_dir: Path, *, seed: int = 19) -> tuple[dict, sp.PLEGeometry]:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    _make_mini_tokenizer(ckpt_dir)
    base = _mini_base_config(group_size=32)
    geom = sp.derive_ple_geometry(base)
    text_cfg = {k: v for k, v in base.items() if k not in ("quantization", "quantization_config", "architectures", "torch_dtype")}
    text_cfg["eos_token_id"] = base["eos_token_id"][0]
    cfg = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "eos_token_id": [base["eos_token_id"][1], base["eos_token_id"][0]],
        "text_config": text_cfg,
        "torch_dtype": "bfloat16",
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    rng = np.random.default_rng(seed)
    D, S, LR = base["hidden_size"], base["hc_count"], base["hc_lowrank"]
    E, I = base["num_experts"], base["moe_intermediate_size"]

    def bf(shape: tuple[int, ...], offset: float = 0.0) -> tuple[str, np.ndarray]:
        return ("BF16", sp.f32_to_bf16_u16(offset + _rand_f32(rng, shape, 0.05)))

    t1: dict[str, tuple[str, np.ndarray]] = {}
    for i in range(base["num_hidden_layers"]):
        lp = f"model.language_model.layers.{i}"
        for hc in ("attn_hyper_connection", "mlp_hyper_connection"):
            t1[f"{lp}.{hc}.hc_norm.weight"] = bf((S * D,))
            t1[f"{lp}.{hc}.input_mix_weight_down.weight"] = bf((LR, S * D))
            t1[f"{lp}.{hc}.block_inject_weight.weight"] = bf((S, S * D))
            t1[f"{lp}.{hc}.input_mix_weight_up.weight"] = bf((S * D, LR))
        if base["layer_types"][i] == "linear_attention":
            t1[f"{lp}.linear_attn.in_proj_qkv.weight"] = bf((128, D))
            t1[f"{lp}.linear_attn.in_proj_z.weight"] = bf((64, D))
            t1[f"{lp}.linear_attn.in_proj_b.weight"] = bf((4, D))
            t1[f"{lp}.linear_attn.in_proj_a.weight"] = bf((4, D))
            # PyTorch [C, 1, K] conv1d
            t1[f"{lp}.linear_attn.conv1d.weight"] = bf((128, 1, 4))
            t1[f"{lp}.linear_attn.A_log"] = ("F32", np.full((4,), 0.5, dtype=np.float32))
            t1[f"{lp}.linear_attn.dt_bias"] = ("F32", np.full((4,), -1.0, dtype=np.float32))
            t1[f"{lp}.linear_attn.norm.weight"] = bf((16,), offset=1.0)
            t1[f"{lp}.linear_attn.out_proj.weight"] = bf((D, 64))
        else:
            t1[f"{lp}.self_attn.q_proj.weight"] = bf((128, D))
            t1[f"{lp}.self_attn.k_proj.weight"] = bf((32, D))
            t1[f"{lp}.self_attn.v_proj.weight"] = bf((32, D))
            t1[f"{lp}.self_attn.o_proj.weight"] = bf((D, 64))
            t1[f"{lp}.self_attn.q_norm.weight"] = bf((32,))
            t1[f"{lp}.self_attn.k_norm.weight"] = bf((32,))
            t1[f"{lp}.self_attn.indexer.index_qk_proj.weight"] = bf((96, D))
            t1[f"{lp}.self_attn.indexer.q_layernorm.weight"] = bf((32,))
            t1[f"{lp}.self_attn.indexer.k_layernorm.weight"] = bf((32,))
        t1[f"{lp}.mlp.gate.weight"] = bf((E, D))
        t1[f"{lp}.mlp.shared_expert_gate.weight"] = bf((1, D))
        # Stacked HF experts (gate_up_proj & down_proj)
        t1[f"{lp}.mlp.experts.gate_up_proj"] = bf((E, 2 * I, D))
        t1[f"{lp}.mlp.experts.down_proj"] = bf((E, D, I))
        t1[f"{lp}.mlp.shared_expert.gate_proj.weight"] = bf((I, D))
        t1[f"{lp}.mlp.shared_expert.up_proj.weight"] = bf((I, D))
        t1[f"{lp}.mlp.shared_expert.down_proj.weight"] = bf((D, I))
        if i == geom.ple_layer_0:
            pp = f"{lp}.ple"
            t1[f"{pp}.key_proj.weight"] = bf((S * D, text_cfg["ple_embed_dim"]))
            t1[f"{pp}.value_proj.weight"] = bf((D, text_cfg["ple_embed_dim"]))
            t1[f"{pp}.norm_key.weight"] = bf((S * D,))
            t1[f"{pp}.norm_query.weight"] = bf((S * D,))
            t1[f"{pp}.norm_conv.weight"] = bf((S * D,))
            t1[f"{pp}.conv1d.weight"] = bf((S * D, 1, 4))

    t1["model.language_model.embed_tokens.weight"] = bf((base["vocab_size"], D))
    t1["lm_head.weight"] = bf((base["vocab_size"], D))
    t1["model.language_model.hyper_connection_mixer.hc_norm.weight"] = bf((S * D,))
    t1["model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"] = bf((LR, S * D))
    t1["model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"] = bf((S * D, LR))
    # Vision weights should be stripped
    t1["model.visual.patch_embed.proj.weight"] = bf((16, 16))

    t2: dict[str, tuple[str, np.ndarray]] = {}
    head_prefix = f"model.language_model.layers.{geom.ple_layer_0}.ple.ple_embedding.ngram_embedding"
    for h, sz in enumerate(geom.head_vocab_sizes):
        t2[f"{head_prefix}.{h}.weight"] = ("BF16", sp.f32_to_bf16_u16(rng.standard_normal((sz, geom.dims)).astype(np.float32) * 0.25))

    s1 = sp.save_safetensors_raw(ckpt_dir / "model-00001-of-00002.safetensors", t1)
    s2 = sp.save_safetensors_raw(ckpt_dir / "model-00002-of-00002.safetensors", t2)
    wm = {k: "model-00001-of-00002.safetensors" for k in t1}
    wm.update({k: "model-00002-of-00002.safetensors" for k in t2})
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": s1 + s2}, "weight_map": wm}, indent=2) + "\n",
        encoding="utf-8",
    )
    return cfg, geom


class TestSpliceALSPLE(unittest.TestCase):
    def test_c_als_quantizer_sqnr_and_packing(self) -> None:
        lib = sp.ensure_quant_lib()
        rng = np.random.default_rng(42)
        x = rng.standard_normal((2048, 64)).astype(np.float32) * 0.25

        w_mm, sc_mm, bi_mm = sp.quantize_ple_rows_als(lib, x, bits=2, group_size=64, method="minmax")
        w_als, sc_als, bi_als = sp.quantize_ple_rows_als(lib, x, bits=2, group_size=64, method="als", n_iters=6)

        rec_mm = sp.dequantize_affine_cpu_np(w_mm, sc_mm, bi_mm, bits=2, group_size=64)
        rec_als = sp.dequantize_affine_cpu_np(w_als, sc_als, bi_als, bits=2, group_size=64)

        sqnr_mm = 10.0 * np.log10(np.mean(x**2) / np.mean((x - rec_mm) ** 2))
        sqnr_als = 10.0 * np.log10(np.mean(x**2) / np.mean((x - rec_als) ** 2))
        self.assertGreater(sqnr_als - sqnr_mm, 1.2, f"Expected >1.2 dB SQNR gain, got {sqnr_als - sqnr_mm:.2f} dB")

        # Verify exact bit-for-bit parity against mx.dequantize (bf16(bf16(sc * q) + bi)) on CPU
        rec_als_bf16 = sp.dequantize_affine_cpu_np(w_als, sc_als, bi_als, bits=2, group_size=64, bf16_round=True)
        dq_mx = mx.dequantize(
            mx.array(w_als),
            mx.array(sc_als).view(mx.bfloat16),
            mx.array(bi_als).view(mx.bfloat16),
            group_size=64,
            bits=2,
            dtype=mx.bfloat16,
            stream=mx.cpu,
        )
        mx.eval(dq_mx)
        np.testing.assert_array_equal(rec_als_bf16, np.array(dq_mx.astype(mx.float32)))

    def test_extract_from_2bit_checkpoint_and_idempotent_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src_2b"
            cache = root / "cache" / "ple_2bit_als.safetensors"
            mtp_cache = root / "cache" / "mtp_r16_v3.safetensors"

            _, geom = _build_mini_tensorfold_ckpt(src, ple_bits=2, ple_gs=64, include_mtp=True)
            res1 = sp.extract_ple_cache(src, cache, mtp_cache_path=mtp_cache)
            self.assertFalse(res1["cached"])
            self.assertEqual(res1["extraction_mode"], "lossless_raw_copy_2bit_g64")
            self.assertEqual(res1["n_shards"], geom.split_ngram_parts)
            self.assertEqual(res1["total_rows"], geom.total_rows)
            self.assertIsNotNone(res1["mtp"])
            self.assertFalse(res1["mtp"]["cached"])

            # Verify 8-byte header alignment for zero-copy mmap
            off0, _ = sp.read_safetensors_header(cache)
            self.assertEqual(off0 % 8, 0)

            # Verify bit-exact shard bytes vs source
            with sp.SafetensorsFile(cache) as c_sf, sp.SafetensorsFile(src / "model-00006-of-00006.safetensors") as s_sf:
                p_pfx = f"language_model.model.layers.{geom.ple_layer_0}.ple.ple_embedding.ngram_embedding"
                for sh in range(geom.split_ngram_parts):
                    for part in ("weight", "scales", "biases"):
                        self.assertEqual(c_sf.read_raw_bytes(f"shard_{sh}.{part}"), s_sf.read_raw_bytes(f"{p_pfx}.shard_{sh}.{part}"))

            # Idempotent second call reuses cache
            mtime_before = cache.stat().st_mtime_ns
            res2 = sp.extract_ple_cache(src, cache, mtp_cache_path=mtp_cache)
            self.assertTrue(res2["cached"])
            self.assertEqual(cache.stat().st_mtime_ns, mtime_before)

    def test_extract_from_bf16_checkpoint_via_als(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hf_dir = root / "hf_bf16"
            cache = root / "ple_2bit_als.safetensors"
            _, geom = _build_mini_hf_bf16_ckpt(hf_dir)
            res = sp.extract_ple_cache(hf_dir, cache)
            self.assertFalse(res["cached"])
            self.assertIn("cpu_als_2bit_g64", res["extraction_mode"])
            ver = sp.verify_ple_cache(cache, expected_geom=geom)
            self.assertEqual(ver["bits"], 2)
            self.assertEqual(ver["group_size"], 64)

    def test_splice_into_tensorfold_4bit_checkpoint(self) -> None:
        from tensorfold.families.qwen4_exp import model as q4_model

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_2b = root / "src_2b"
            src_4b = root / "src_4b"
            out_copy = root / "out_copy"
            out_link = root / "out_link"
            cache = root / "ple_2bit_als.safetensors"
            mtp_cache = root / "mtp.safetensors"

            _build_mini_tensorfold_ckpt(src_2b, ple_bits=2, ple_gs=64, include_mtp=True, seed=1)
            _build_mini_tensorfold_ckpt(src_4b, ple_bits=4, ple_gs=32, include_mtp=True, seed=2)
            sp.extract_ple_cache(src_2b, cache, mtp_cache_path=mtp_cache)

            res_copy = sp.splice_checkpoint(src_4b, out_copy, cache_path=cache, mtp_cache_path=mtp_cache)
            res_link = sp.splice_checkpoint(src_4b, out_link, cache_path=cache, mtp_cache_path=mtp_cache, link_unchanged=True)

            src_total_bytes = sum(p.stat().st_size for p in src_4b.glob("*.safetensors"))
            self.assertLess(res_copy["total_bytes"], src_total_bytes)
            self.assertTrue(res_copy["verification"]["gpu_resident_on_48gb_m5"])
            idx_link = json.loads((out_link / "model.safetensors.index.json").read_text(encoding="utf-8"))
            idx_copy = json.loads((out_copy / "model.safetensors.index.json").read_text(encoding="utf-8"))
            bb_fname_link = idx_link["weight_map"]["language_model.model.layers.0.mlp.gate.weight"]
            bb_fname_copy = idx_copy["weight_map"]["language_model.model.layers.0.mlp.gate.weight"]
            self.assertTrue((out_link / bb_fname_link).is_symlink())
            self.assertFalse((out_copy / bb_fname_copy).is_symlink())
            self.assertEqual(res_copy["total_bytes"], res_link["total_bytes"])

            # Verify TensorFold CPU load + forward pass
            m, _ = q4_model.load(out_copy)
            c = m.make_cache()
            logits = m(np.array([[1, 2, 3, 4]], dtype=np.int64), c)
            mx.eval(logits)
            self.assertEqual(tuple(logits.shape), (1, 4, 256))
            self.assertTrue(bool(mx.all(mx.isfinite(logits)).item()))

    def test_splice_into_mlx_lm_4bit_to_tensorfold_and_mlx_lm(self) -> None:
        from tensorfold.families.qwen4_exp import model as q4_model
        from tensorfold.families.qwen4_exp import mtp as q4_mtp

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_2b = root / "src_2b"
            mlx_in = root / "mlx_lm_4bit"
            out_tf = root / "out_tf"
            out_mlxlm = root / "out_mlxlm"
            cache = root / "ple_2bit_als.safetensors"
            mtp_cache = root / "mtp.safetensors"

            _build_mini_tensorfold_ckpt(src_2b, ple_bits=2, ple_gs=64, include_mtp=True, seed=3)
            _, geom = _build_mini_mlx_lm_ckpt(mlx_in, seed=4)
            sp.extract_ple_cache(src_2b, cache, mtp_cache_path=mtp_cache)

            # 1. mlx_lm -> tensorfold (with MTP spliced, g64->g32 widened, norms converted to around_zero)
            res_tf = sp.splice_checkpoint(mlx_in, out_tf, cache_path=cache, mtp_cache_path=mtp_cache, target_format="tensorfold")
            self.assertTrue(res_tf["widened_g64_to_g32"])
            self.assertTrue(res_tf["around_one_converted_to_zero"])
            self.assertTrue(res_tf["mtp_spliced"])

            out_cfg = json.loads((out_tf / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(out_cfg["model_type"], "qwen4_exp")
            self.assertEqual(out_cfg["quantization"]["group_size"], 32)
            # ple_eos must be first even though input top-level eos_token_id was reversed
            self.assertEqual(out_cfg["eos_token_id"][0], 253)

            # Verify g64 -> g32 widening is bit-exact 0.0 error
            idx_tf = json.loads((out_tf / "model.safetensors.index.json").read_text(encoding="utf-8"))
            tf_out_k = "language_model.model.layers.0.linear_attn.out_proj"
            with sp.SafetensorsFile(mlx_in / "model-00001-of-00002.safetensors") as f_in, sp.SafetensorsFile(
                out_tf / idx_tf["weight_map"][f"{tf_out_k}.weight"]
            ) as f_out:
                _, w_in = f_in.read_array("model.layers.0.linear_attn.out_proj.weight")
                _, sc_in = f_in.read_array("model.layers.0.linear_attn.out_proj.scales")
                _, bi_in = f_in.read_array("model.layers.0.linear_attn.out_proj.biases")
                _, w_out = f_out.read_array(f"{tf_out_k}.weight")
                _, sc_out = f_out.read_array(f"{tf_out_k}.scales")
                _, bi_out = f_out.read_array(f"{tf_out_k}.biases")
                dq_in = sp.dequantize_affine_cpu_np(w_in, sc_in, bi_in, bits=4, group_size=64)
                dq_out = sp.dequantize_affine_cpu_np(w_out, sc_out, bi_out, bits=4, group_size=32)
                np.testing.assert_array_equal(dq_in, dq_out)

            # Load BOTH main model and spliced MTP on CPU
            m, _ = q4_model.load(out_tf)
            head = q4_mtp.load(out_tf, m.args)
            c = m.make_cache()
            logits = m(np.array([[10, 20, 30]], dtype=np.int64), c)
            mx.eval(logits)
            self.assertTrue(bool(mx.all(mx.isfinite(logits)).item()))
            streams = m.__dict__["last_streams"][None, -1:]
            emb = m.model.embed_tokens(mx.array([[11]], dtype=mx.int32))
            mx.eval(emb, streams)
            mixed, out_streams = head(emb, streams, head.make_cache())
            mx.eval(mixed, out_streams)
            self.assertTrue(bool(mx.all(mx.isfinite(mixed)).item()))

            # 2. mlx_lm -> mlx_lm (per-head 2-bit g64 slicing)
            res_mlxlm = sp.splice_checkpoint(
                mlx_in, out_mlxlm, cache_path=cache, target_format="mlx_lm", link_unchanged=True
            )
            self.assertEqual(res_mlxlm["verification"]["format"], "mlx_lm_4bit")
            self.assertEqual(res_mlxlm["verification"]["ple_units_verified"], geom.heads)
            with sp.SafetensorsFile(cache) as c_sf:
                idx_out = json.loads((out_mlxlm / "model.safetensors.index.json").read_text(encoding="utf-8"))
                h_k = f"model.layers.{geom.ple_layer_0}.ple.ple_embedding.ngram_embedding.1.weight"
                with sp.SafetensorsFile(out_mlxlm / idx_out["weight_map"][h_k]) as h_sf:
                    _, head1_w = h_sf.read_array(h_k)
                # Verify head 1 slice matches global range [head_offsets[1] : head_offsets[1] + head_vocab_sizes[1]]
                off1, sz1 = geom.head_offsets[1], geom.head_vocab_sizes[1]
                expected_rows = []
                for sh in range(geom.split_ngram_parts):
                    s0, s1 = geom.shard_starts[sh], geom.shard_starts[sh + 1]
                    lo, hi = max(off1, s0), min(off1 + sz1, s1)
                    if hi > lo:
                        expected_rows.append(np.asarray(c_sf.memmap_array(f"shard_{sh}.weight")[lo - s0 : hi - s0]))
                np.testing.assert_array_equal(head1_w, np.concatenate(expected_rows, axis=0))

    def test_splice_into_merged_hf_bf16_checkpoint(self) -> None:
        from tensorfold.families.qwen4_exp import model as q4_model

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_2b = root / "src_2b"
            hf_dir = root / "hf_bf16"
            out_dir = root / "out_hf_spliced"
            cache = root / "ple_2bit_als.safetensors"
            mtp_cache = root / "mtp.safetensors"

            _build_mini_tensorfold_ckpt(src_2b, ple_bits=2, ple_gs=64, include_mtp=True, seed=5)
            _build_mini_hf_bf16_ckpt(hf_dir, seed=6)
            sp.extract_ple_cache(src_2b, cache, mtp_cache_path=mtp_cache)

            res = sp.splice_checkpoint(hf_dir, out_dir, cache_path=cache, mtp_cache_path=mtp_cache)
            self.assertEqual(res["source_format"], "hf_bf16")
            self.assertTrue(res["mtp_spliced"])
            self.assertTrue(res["verification"]["gpu_resident_on_48gb_m5"])

            idx = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
            self.assertFalse(any("visual" in k for k in idx["weight_map"]))

            m, _ = q4_model.load(out_dir)
            logits = m(np.array([[2, 3, 5]], dtype=np.int64), m.make_cache())
            mx.eval(logits)
            self.assertEqual(tuple(logits.shape), (1, 3, 256))
            self.assertTrue(bool(mx.all(mx.isfinite(logits)).item()))

    def test_corrupt_or_mismatched_inputs_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_2b = root / "src_2b"
            other = root / "other"
            cache = root / "ple.safetensors"

            _build_mini_tensorfold_ckpt(src_2b, ple_bits=2, ple_gs=64, include_mtp=False)
            _build_mini_tensorfold_ckpt(other, ple_bits=4, ple_gs=32, include_mtp=False)
            sp.extract_ple_cache(src_2b, cache)

            # Corrupt config geometry in `other` so cache verification rejects mismatch
            cfg_p = other / "config.json"
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            cfg["ngram_vocab_size_base"] = 128
            cfg_p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
            with self.assertRaises(ValueError):
                sp.splice_checkpoint(other, root / "out_fail", cache_path=cache)

            # In-place splice refused
            with self.assertRaises(ValueError):
                sp.splice_checkpoint(src_2b, src_2b, cache_path=cache)

            # CLI exit code test
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "scripts" / "splice_als_ple.py"), "verify", "--cache", str(cache)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            parsed = json.loads(proc.stdout)
            self.assertEqual(parsed["cache"]["bits"], 2)


if __name__ == "__main__":
    unittest.main()
