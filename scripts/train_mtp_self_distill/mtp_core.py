"""Trainable Multi-Step Chained FlashMTP with exact shifted-attention BPTT, L2-SP delta parameterization,
and Straight-Through Estimator (STE) 4-bit g32 quantization-aware training."""
from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.switch_layers import SwitchGLU

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = Path(os.environ.get("QWEN4_MODEL_DIR", str(ROOT / "weights" / "qwen4-35b-a3b-mlx-4bit")))


def ste_q4_bf16(w_fp32: mx.array, group_size: int = 32, bits: int = 4) -> mx.array:
    """Quantize fp32 master weight to bf16 affine 4-bit g32 with Straight-Through Estimator."""
    w_bf = w_fp32.astype(mx.bfloat16)
    wq, s, b = mx.quantize(w_bf, group_size=group_size, bits=bits)
    wd = mx.dequantize(wq, s, b, group_size=group_size, bits=bits, dtype=mx.bfloat16)
    return w_bf + mx.stop_gradient(wd - w_bf)


class DeltaCenteredRMSNorm(nn.Module):
    """CenteredRMSNorm parameterized as w = w0 + dw (no _derived cache so gradients always flow)."""

    def __init__(self, w0: mx.array, eps: float, group: int | None = None, trainable: bool = True) -> None:
        super().__init__()
        self.eps = eps
        self.group = group
        self._trainable = trainable
        self.__dict__["_w0"] = w0.astype(mx.float32)
        if trainable:
            self.dw = mx.zeros_like(self._w0)

    def effective_weight(self) -> mx.array:
        return (self._w0 + self.dw) if self._trainable else self._w0

    def __call__(self, x: mx.array) -> mx.array:
        scale = 1.0 + self.effective_weight()
        y = x.astype(mx.float32)
        if self.group is not None:
            y = y.reshape(*y.shape[:-1], -1, self.group)
            scale = scale.reshape(-1, self.group)
        y = y * mx.rsqrt(mx.mean(mx.square(y), axis=-1, keepdims=True) + self.eps)
        return (y * scale).reshape(x.shape).astype(x.dtype)


class DeltaBF16Linear(nn.Module):
    """Unquantized bf16 Linear parameterized as w = w0 + dw."""

    def __init__(self, w0: mx.array, trainable: bool = True) -> None:
        super().__init__()
        self._trainable = trainable
        self.__dict__["_w0"] = w0.astype(mx.float32)
        if trainable:
            self.dw = mx.zeros_like(self._w0)

    def effective_weight(self) -> mx.array:
        return ((self._w0 + self.dw) if self._trainable else self._w0).astype(mx.bfloat16)

    def __call__(self, x: mx.array) -> mx.array:
        return x @ self.effective_weight().astype(x.dtype).T


class DeltaQ4Linear(nn.Module):
    """4-bit g32 Linear with modes: 'frozen', 'full' (w0 + dw), or 'lora' (w0 + B @ A), optional STE Q4."""

    def __init__(
        self,
        w_q: mx.array,
        scales: mx.array,
        biases: mx.array,
        *,
        group_size: int = 32,
        bits: int = 4,
        mode: str = "full",
        lora_rank: int = 64,
        use_ste: bool = True,
    ) -> None:
        super().__init__()
        self.group_size = group_size
        self.bits = bits
        self.mode = mode
        self.use_ste = use_ste
        self.__dict__["_wq"] = w_q
        self.__dict__["_scales"] = scales
        self.__dict__["_biases"] = biases

        if mode != "frozen":
            w0 = mx.dequantize(w_q, scales, biases, group_size=group_size, bits=bits, dtype=mx.float32)
            mx.eval(w0)
            self.__dict__["_w0"] = w0
            out_dim, in_dim = w0.shape
            if mode == "full":
                self.dw = mx.zeros_like(w0)
            elif mode == "lora":
                scale = 1.0 / math.sqrt(in_dim)
                self.lora_a = mx.random.normal((lora_rank, in_dim), dtype=mx.float32) * scale
                self.lora_b = mx.zeros((out_dim, lora_rank), dtype=mx.float32)
            else:
                raise ValueError(f"Unknown mode: {mode}")

    def effective_weight_fp32(self) -> mx.array:
        if self.mode == "full":
            return self._w0 + self.dw
        if self.mode == "lora":
            return self._w0 + (self.lora_b @ self.lora_a)
        return mx.dequantize(self._wq, self._scales, self._biases,
                             group_size=self.group_size, bits=self.bits, dtype=mx.float32)

    def export_quantized(self) -> tuple[mx.array, mx.array, mx.array]:
        if self.mode == "frozen":
            return self._wq, self._scales, self._biases
        w_bf = self.effective_weight_fp32().astype(mx.bfloat16)
        return mx.quantize(w_bf, group_size=self.group_size, bits=self.bits)

    def __call__(self, x: mx.array) -> mx.array:
        if self.mode == "frozen":
            return mx.quantized_matmul(
                x, self._wq, self._scales, self._biases,
                transpose=True, group_size=self.group_size, bits=self.bits,
            )
        cached = self.__dict__.get("_step_w")
        if cached is not None:
            return x @ cached.astype(x.dtype).T
        w = self.effective_weight_fp32()
        w_eff = ste_q4_bf16(w, self.group_size, self.bits) if self.use_ste else w.astype(mx.bfloat16)
        return x @ w_eff.astype(x.dtype).T

    def cache_step_weight(self) -> None:
        if self.mode != "frozen":
            w = self.effective_weight_fp32()
            self.__dict__["_step_w"] = ste_q4_bf16(w, self.group_size, self.bits) if self.use_ste else w.astype(mx.bfloat16)

    def clear_step_weight(self) -> None:
        self.__dict__.pop("_step_w", None)


class TrainableHyperConnection(nn.Module):
    def __init__(self, weights: dict[str, mx.array], prefix: str, cfg, *, combine: bool = True,
                 mode: str = "full", norm_trainable: bool = True, use_ste: bool = True, lora_rank: int = 64,
                 qspecs: dict[str, tuple[int, int]] | None = None) -> None:
        super().__init__()
        self.streams = cfg.hc_count
        self.dims = cfg.hidden_size
        self.combine = combine
        gs_d, b_d = (qspecs or {}).get(f"{prefix}.input_mix_weight_down", (cfg.group_size, cfg.bits))
        gs_u, b_u = (qspecs or {}).get(f"{prefix}.input_mix_weight_up", (cfg.group_size, cfg.bits))
        self.hc_norm = DeltaCenteredRMSNorm(
            weights[f"{prefix}.hc_norm.weight"], cfg.rms_norm_eps, group=cfg.hidden_size, trainable=norm_trainable
        )
        self.input_mix_weight_down = DeltaQ4Linear(
            weights[f"{prefix}.input_mix_weight_down.weight"],
            weights[f"{prefix}.input_mix_weight_down.scales"],
            weights[f"{prefix}.input_mix_weight_down.biases"],
            group_size=gs_d, bits=b_d, mode=mode, use_ste=use_ste, lora_rank=lora_rank,
        )
        self.input_mix_weight_up = DeltaQ4Linear(
            weights[f"{prefix}.input_mix_weight_up.weight"],
            weights[f"{prefix}.input_mix_weight_up.scales"],
            weights[f"{prefix}.input_mix_weight_up.biases"],
            group_size=gs_u, bits=b_u, mode=mode, use_ste=use_ste, lora_rank=lora_rank,
        )
        if combine:
            gs_b, b_b = (qspecs or {}).get(f"{prefix}.block_inject_weight", (cfg.group_size, cfg.bits))
            self.block_inject_weight = DeltaQ4Linear(
                weights[f"{prefix}.block_inject_weight.weight"],
                weights[f"{prefix}.block_inject_weight.scales"],
                weights[f"{prefix}.block_inject_weight.biases"],
                group_size=gs_b, bits=b_b, mode=mode, use_ste=use_ste, lora_rank=min(lora_rank, 4),
            )

    def __call__(self, h: mx.array):
        normed = self.hc_norm(h)
        mix = nn.silu(self.input_mix_weight_down(normed) / self.streams)
        mix = mx.sigmoid(self.input_mix_weight_up(mix))
        shape = (*h.shape[:-1], self.streams, self.dims)
        mixed = mx.mean(mix.reshape(shape) * normed.reshape(shape), axis=-2)
        if not self.combine:
            return mixed
        inject = 2.0 * mx.sigmoid(self.block_inject_weight(normed) / self.streams)
        return mixed, inject


class TrainableSparseAttention(nn.Module):
    """Exact MTP SparseAttention supporting both Pass-1 causal SDPA and Pass-k exact shifted-chain attention."""

    def __init__(self, weights: dict[str, mx.array], prefix: str, cfg, *,
                 attn_mode: str = "full", norm_trainable: bool = True, use_ste: bool = True, lora_rank: int = 64,
                 qspecs: dict[str, tuple[int, int]] | None = None) -> None:
        super().__init__()
        self.heads = cfg.num_attention_heads      # 16
        self.kv_heads = cfg.num_key_value_heads   # 2
        self.dims = cfg.head_dim                  # 256
        self.scale = self.dims ** -0.5
        self.rotary_dim = cfg.rotary_dim          # 64
        self.base = cfg.rope_theta
        self.gqa_rep = self.heads // self.kv_heads  # 8

        gs_q, b_q = (qspecs or {}).get(f"{prefix}.q_proj", (cfg.group_size, cfg.bits))
        gs_k, b_k = (qspecs or {}).get(f"{prefix}.k_proj", (cfg.group_size, cfg.bits))
        gs_v, b_v = (qspecs or {}).get(f"{prefix}.v_proj", (cfg.group_size, cfg.bits))
        gs_o, b_o = (qspecs or {}).get(f"{prefix}.o_proj", (cfg.group_size, cfg.bits))
        self.q_proj = DeltaQ4Linear(
            weights[f"{prefix}.q_proj.weight"], weights[f"{prefix}.q_proj.scales"], weights[f"{prefix}.q_proj.biases"],
            group_size=gs_q, bits=b_q, mode=attn_mode, use_ste=use_ste, lora_rank=lora_rank,
        )
        self.k_proj = DeltaQ4Linear(
            weights[f"{prefix}.k_proj.weight"], weights[f"{prefix}.k_proj.scales"], weights[f"{prefix}.k_proj.biases"],
            group_size=gs_k, bits=b_k, mode=attn_mode, use_ste=use_ste, lora_rank=min(lora_rank, 64),
        )
        self.v_proj = DeltaQ4Linear(
            weights[f"{prefix}.v_proj.weight"], weights[f"{prefix}.v_proj.scales"], weights[f"{prefix}.v_proj.biases"],
            group_size=gs_v, bits=b_v, mode=attn_mode, use_ste=use_ste, lora_rank=min(lora_rank, 64),
        )
        self.o_proj = DeltaQ4Linear(
            weights[f"{prefix}.o_proj.weight"], weights[f"{prefix}.o_proj.scales"], weights[f"{prefix}.o_proj.biases"],
            group_size=gs_o, bits=b_o, mode=attn_mode, use_ste=use_ste, lora_rank=lora_rank,
        )
        self.q_norm = DeltaCenteredRMSNorm(weights[f"{prefix}.q_norm.weight"], cfg.rms_norm_eps, trainable=norm_trainable)
        self.k_norm = DeltaCenteredRMSNorm(weights[f"{prefix}.k_norm.weight"], cfg.rms_norm_eps, trainable=norm_trainable)

    def _project_qkvg(self, x: mx.array, rope_offset: int) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        """x: [1, L, 2048] -> (Q [1, 16, L, 256], K [1, 2, L, 256], V [1, 2, L, 256], gate [1, L, 4096])."""
        batch, length, _ = x.shape
        q_full = self.q_proj(x).reshape(batch, length, self.heads, 2 * self.dims)
        queries, gate = q_full[..., : self.dims], q_full[..., self.dims:]
        gate = gate.reshape(batch, length, self.heads * self.dims)
        queries = self.q_norm(queries).transpose(0, 2, 1, 3)
        keys = self.k_norm(self.k_proj(x).reshape(batch, length, self.kv_heads, self.dims)).transpose(0, 2, 1, 3)
        values = self.v_proj(x).reshape(batch, length, self.kv_heads, self.dims).transpose(0, 2, 1, 3)
        queries = mx.fast.rope(queries, self.rotary_dim, traditional=False, base=self.base, scale=1.0, offset=rope_offset)
        keys = mx.fast.rope(keys, self.rotary_dim, traditional=False, base=self.base, scale=1.0, offset=rope_offset)
        return queries, keys, values, gate

    def forward_pass1(self, x: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        """Standard causal SDPA for step k=1 over full sequence [1, T, 2048]. Returns (out, K1, V1)."""
        queries, keys, values, gate = self._project_qkvg(x, rope_offset=0)
        mask = "causal" if x.shape[1] > 1 else None
        out = mx.fast.scaled_dot_product_attention(queries, keys, values, scale=self.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(1, x.shape[1], -1)
        return self.o_proj(out * mx.sigmoid(gate)), keys, values

    def forward_pass_k(
        self,
        x: mx.array,
        k1: mx.array,
        v1: mx.array,
        chain_ks: list[mx.array],
        chain_vs: list[mx.array],
        anchor_start: int,
        step_k: int,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Exact parallel shifted-chain attention for step k >= 2.

        Anchor w in [0, N_k) has absolute position i = anchor_start + w and RoPE position i + step_k - 1.
        It attends to Pass-1 KV at positions [0 .. i] PLUS its own chain KV from steps [2 .. step_k].
        """
        N_k = x.shape[1]
        rope_offset = anchor_start + step_k - 1
        queries, keys, values, gate = self._project_qkvg(x, rope_offset=rope_offset)

        M = anchor_start + N_k
        # Repeat GQA KV heads (2 -> 16)
        k1_vis = mx.repeat(k1[:, :, :M, :], self.gqa_rep, axis=1)   # [1, 16, M, 256]
        v1_vis = mx.repeat(v1[:, :, :M, :], self.gqa_rep, axis=1)   # [1, 16, M, 256]

        # Base Pass-1 causal attention scores: [1, 16, N_k, M]
        scores_base = (queries.astype(mx.float32) @ k1_vis.astype(mx.float32).transpose(0, 1, 3, 2)) * self.scale
        q_abs = (anchor_start + mx.arange(N_k))[:, None]   # [N_k, 1]
        k_abs = mx.arange(M)[None, :]                      # [1, M]
        causal_ok = k_abs <= q_abs                         # [N_k, M]
        scores_base = mx.where(causal_ok[None, None, :, :], scores_base, -1e9)

        # Chain self-keys from steps 2 .. step_k (anchor w attends ONLY to its own chain_ks[s][w])
        all_chain_k = [ck[:, :, :N_k, :] for ck in chain_ks] + [keys]
        all_chain_v = [cv[:, :, :N_k, :] for cv in chain_vs] + [values]

        chain_scores = []
        chain_v_reps = []
        q_f32 = queries.astype(mx.float32)
        for ck, cv in zip(all_chain_k, all_chain_v):
            ck_rep = mx.repeat(ck, self.gqa_rep, axis=1)   # [1, 16, N_k, 256]
            cv_rep = mx.repeat(cv, self.gqa_rep, axis=1)   # [1, 16, N_k, 256]
            sc = mx.sum(q_f32 * ck_rep.astype(mx.float32), axis=-1, keepdims=True) * self.scale  # [1, 16, N_k, 1]
            chain_scores.append(sc)
            chain_v_reps.append(cv_rep)

        all_scores = mx.concatenate([scores_base, *chain_scores], axis=-1)   # [1, 16, N_k, M + k - 1]
        probs = mx.softmax(all_scores, axis=-1).astype(queries.dtype)

        out = probs[..., :M] @ v1_vis                                        # [1, 16, N_k, 256]
        for idx, cv_rep in enumerate(chain_v_reps):
            p_s = probs[..., M + idx : M + idx + 1]                          # [1, 16, N_k, 1]
            out = out + p_s * cv_rep

        out = out.transpose(0, 2, 1, 3).reshape(1, N_k, -1)
        return self.o_proj(out * mx.sigmoid(gate)), keys, values


class TrainableSparseMoE(nn.Module):
    """MTP SparseMoE with frozen 4-bit 256-expert SwitchGLU and trainable shared_expert + gates."""

    def __init__(self, weights: dict[str, mx.array], prefix: str, cfg, *,
                 shared_mode: str = "full", gate_trainable: bool = True, use_ste: bool = True, lora_rank: int = 64,
                 qspecs: dict[str, tuple[int, int]] | None = None) -> None:
        super().__init__()
        self.top_k = cfg.num_experts_per_tok
        self.gate = DeltaBF16Linear(weights[f"{prefix}.gate.weight"], trainable=gate_trainable)
        self.shared_expert_gate = DeltaBF16Linear(weights[f"{prefix}.shared_expert_gate.weight"], trainable=gate_trainable)

        gs_g, b_g = (qspecs or {}).get(f"{prefix}.shared_expert.gate_proj", (cfg.group_size, cfg.bits))
        gs_u, b_u = (qspecs or {}).get(f"{prefix}.shared_expert.up_proj", (cfg.group_size, cfg.bits))
        gs_d, b_d = (qspecs or {}).get(f"{prefix}.shared_expert.down_proj", (cfg.group_size, cfg.bits))
        self.shared_gate_proj = DeltaQ4Linear(
            weights[f"{prefix}.shared_expert.gate_proj.weight"],
            weights[f"{prefix}.shared_expert.gate_proj.scales"],
            weights[f"{prefix}.shared_expert.gate_proj.biases"],
            group_size=gs_g, bits=b_g, mode=shared_mode, use_ste=use_ste, lora_rank=lora_rank,
        )
        self.shared_up_proj = DeltaQ4Linear(
            weights[f"{prefix}.shared_expert.up_proj.weight"],
            weights[f"{prefix}.shared_expert.up_proj.scales"],
            weights[f"{prefix}.shared_expert.up_proj.biases"],
            group_size=gs_u, bits=b_u, mode=shared_mode, use_ste=use_ste, lora_rank=lora_rank,
        )
        self.shared_down_proj = DeltaQ4Linear(
            weights[f"{prefix}.shared_expert.down_proj.weight"],
            weights[f"{prefix}.shared_expert.down_proj.scales"],
            weights[f"{prefix}.shared_expert.down_proj.biases"],
            group_size=gs_d, bits=b_d, mode=shared_mode, use_ste=use_ste, lora_rank=lora_rank,
        )

        # Frozen quantized SwitchGLU (kept outside trainable parameter tree!)
        gs_sw, b_sw = (qspecs or {}).get(f"{prefix}.switch_mlp.gate_proj", (cfg.group_size, cfg.bits))
        sglu = SwitchGLU(cfg.hidden_size, cfg.moe_intermediate_size, cfg.num_experts)
        nn.quantize(sglu, group_size=gs_sw, bits=b_sw)
        sglu_weights = [
            (k[len(f"{prefix}.switch_mlp."):], v)
            for k, v in weights.items()
            if k.startswith(f"{prefix}.switch_mlp.")
        ]
        sglu.load_weights(sglu_weights, strict=True)
        mx.eval(sglu.parameters())
        self.__dict__["_switch_mlp"] = sglu

    def __call__(self, x: mx.array) -> mx.array:
        probs = mx.softmax(self.gate(x), axis=-1, precise=True)
        experts = mx.stop_gradient(mx.argpartition(probs, kth=-self.top_k, axis=-1)[..., -self.top_k:])
        weights = mx.take_along_axis(probs, experts, axis=-1)
        weights = weights / weights.sum(axis=-1, keepdims=True)
        routed = (self._switch_mlp(x, experts) * weights[..., None]).sum(axis=-2)
        shared_h = nn.silu(self.shared_gate_proj(x)) * self.shared_up_proj(x)
        shared = self.shared_down_proj(shared_h) * mx.sigmoid(self.shared_expert_gate(x))
        return routed + shared


def _write_back(h: mx.array, branch: mx.array, inject: mx.array) -> mx.array:
    return h + (branch[..., None, :] * inject[..., None]).reshape(h.shape)


def _checkpoint_key_map(ckpt_dir: Path) -> tuple[dict[str, str], dict[str, Any] | None]:
    """Return (tensor_key -> filename, index_json_or_None) without loading multi-GB weight tensors."""

    idx_path = ckpt_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        idx = json.loads(idx_path.read_text())
        return dict(idx.get("weight_map") or {}), idx
    from tensorfold.families.qwen4_exp.host_table import read_header

    key_map: dict[str, str] = {}
    for sf in sorted(ckpt_dir.glob("*.safetensors")):
        for key in read_header(sf):
            key_map[key] = sf.name
    return key_map, None


def _load_tensors(ckpt_dir: Path, key_map: dict[str, str], keys: set[str]) -> dict[str, mx.array]:
    shards = sorted({key_map[k] for k in keys if k in key_map})
    out: dict[str, mx.array] = {}
    for fname in shards:
        loaded = mx.load(str(ckpt_dir / fname), stream=mx.cpu)
        for k in keys:
            if k in loaded:
                out[k] = loaded[k]
    if out:
        mx.eval(list(out.values()))
    return out


def _detect_norm_around_one(ckpt_dir: Path, key_map: dict[str, str]) -> bool:
    from tensorfold.families.qwen4_exp.model import norms_stored_around_one

    anchors = sorted(
        k for k in key_map
        if k.endswith(".attn_hyper_connection.hc_norm.weight") and ".mtp." not in k and not k.startswith("mtp.")
    )[:16]
    if not anchors:
        return False
    loaded = _load_tensors(ckpt_dir, key_map, set(anchors))
    stripped = {
        (k[len("language_model."):] if k.startswith("language_model.") else k): v
        for k, v in loaded.items()
    }
    return bool(norms_stored_around_one(stripped))


def _infer_qspec(w: mx.array, s: mx.array, cfg_gs: int, cfg_bits: int) -> tuple[int, int]:
    """Infer (group_size, bits) directly from packed weight & scale shapes when feasible."""

    groups = int(s.shape[-1])
    wcols = int(w.shape[-1])
    if groups > 0 and wcols > 0:
        for bits in (4, 8, 2, 3, 5, 6):
            in_dim = (wcols * 32) // bits
            if in_dim % groups == 0 and (in_dim // groups) in (32, 64, 128):
                return in_dim // groups, bits
    return int(cfg_gs), int(cfg_bits)


def _find_donor_mtp(model_dir: Path, explicit: Path | None = None) -> Path:
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    env_donor = os.environ.get("QWEN4_DONOR_MTP_DIR")
    if env_donor:
        candidates.append(Path(env_donor))
    cache_hub = Path.home() / ".cache" / "huggingface" / "hub"
    for pat in (
        "models--vkhrystych--Qwen4-35B-A3B-M5-Speedrun/snapshots/*",
        "models--Vontra--Qwen3.8-Flash-Next-*/snapshots/*",
        "models--*Qwen4*/snapshots/*",
    ):
        candidates.extend(sorted(cache_hub.glob(pat)))
    candidates.append(ROOT / "weights" / "qwen4-35b-a3b-mlx-4bit")
    for cand in candidates:
        if not cand.is_dir() or cand.resolve() == model_dir.resolve():
            continue
        kmap, _ = _checkpoint_key_map(cand)
        if any(k.startswith("language_model.mtp.") or k.startswith("mtp.") for k in kmap):
            return cand
    raise FileNotFoundError(
        f"No mtp.* weights in {model_dir} and no donor MTP checkpoint found; pass --donor-mtp <dir>."
    )


def resolve_checkpoint_mtp_tensors(
    model_dir: Path | str,
    donor_mtp_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Resolve embed_tokens, lm_head, mtp.* tensors, shard map, prefix & norm convention for any Qwen4 MLX dir."""

    model_dir = Path(model_dir)
    config = json.loads((model_dir / "config.json").read_text())
    from tensorfold.families.qwen4_exp.model_layers import Config

    cfg = Config.from_dict(config)
    key_map, idx_json = _checkpoint_key_map(model_dir)

    if "language_model.model.embed_tokens.weight" in key_map:
        emb_pref = "language_model.model.embed_tokens"
    elif "model.embed_tokens.weight" in key_map:
        emb_pref = "model.embed_tokens"
    else:
        raise KeyError(f"Could not find embed_tokens in {model_dir}")

    if "language_model.lm_head.weight" in key_map:
        head_pref = "language_model.lm_head"
    elif "lm_head.weight" in key_map:
        head_pref = "lm_head"
    elif config.get("tie_word_embeddings"):
        head_pref = emb_pref
    else:
        raise KeyError(f"Could not find lm_head in {model_dir}")

    wanted_base = {
        f"{emb_pref}.{s}" for s in ("weight", "scales", "biases") if f"{emb_pref}.{s}" in key_map
    } | {
        f"{head_pref}.{s}" for s in ("weight", "scales", "biases") if f"{head_pref}.{s}" in key_map
    }
    base_tensors = _load_tensors(model_dir, key_map, wanted_base)
    norm_around_one = _detect_norm_around_one(model_dir, key_map)

    own_mtp_keys = [k for k in key_map if k.startswith("language_model.mtp.") or k.startswith("mtp.")]
    if own_mtp_keys:
        mtp_source_dir = model_dir
        src_map = key_map
        mtp_src_prefix = "language_model.mtp." if any(k.startswith("language_model.mtp.") for k in own_mtp_keys) else "mtp."
        mtp_export_prefix = mtp_src_prefix
        mtp_src_keys = own_mtp_keys
        mtp_shards = sorted({key_map[k] for k in own_mtp_keys})
        from_donor = False
        donor_norm_around_one = norm_around_one
    else:
        from_donor = True
        donor_path = _find_donor_mtp(model_dir, Path(donor_mtp_dir) if donor_mtp_dir else None)
        mtp_source_dir = donor_path
        src_map, _ = _checkpoint_key_map(donor_path)
        mtp_src_keys = [k for k in src_map if k.startswith("language_model.mtp.") or k.startswith("mtp.")]
        mtp_src_prefix = "language_model.mtp." if any(k.startswith("language_model.mtp.") for k in mtp_src_keys) else "mtp."
        mtp_export_prefix = "language_model.mtp." if emb_pref.startswith("language_model.") else "mtp."
        mtp_shards = []
        donor_norm_around_one = _detect_norm_around_one(donor_path, src_map)

    raw_mtp = _load_tensors(mtp_source_dir, src_map, set(mtp_src_keys))
    mtp_weights: dict[str, mx.array] = {}
    mtp_dtypes: dict[str, mx.Dtype] = {}
    qspecs: dict[str, tuple[int, int]] = {}
    for k, v in raw_mtp.items():
        short = k[len(mtp_src_prefix):]
        mtp_dtypes[short] = v.dtype
        if donor_norm_around_one and (
            short.endswith(".hc_norm.weight")
            or short in ("pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight",
                         "layers.0.self_attn.q_norm.weight", "layers.0.self_attn.k_norm.weight",
                         "layers.0.self_attn.indexer.q_layernorm.weight", "layers.0.self_attn.indexer.k_layernorm.weight")
        ):
            mtp_weights[short] = v.astype(mx.float32) - 1.0
        else:
            mtp_weights[short] = v

    for short in list(mtp_weights):
        if short.endswith(".scales"):
            stem = short[:-len(".scales")]
            w_arr = mtp_weights.get(f"{stem}.weight")
            if w_arr is not None:
                qspecs[stem] = _infer_qspec(w_arr, mtp_weights[short], cfg.group_size, cfg.bits)

    emb_dict = {s: base_tensors[f"{emb_pref}.{s}"] for s in ("weight", "scales", "biases") if f"{emb_pref}.{s}" in base_tensors}
    head_dict = {s: base_tensors[f"{head_pref}.{s}"] for s in ("weight", "scales", "biases") if f"{head_pref}.{s}" in base_tensors}
    emb_qspec = _infer_qspec(emb_dict["weight"], emb_dict["scales"], cfg.group_size, cfg.bits) if "scales" in emb_dict else None
    head_qspec = _infer_qspec(head_dict["weight"], head_dict["scales"], cfg.group_size, cfg.bits) if "scales" in head_dict else None

    return {
        "model_dir": model_dir,
        "config": config,
        "cfg": cfg,
        "key_map": key_map,
        "index_json": idx_json,
        "emb": emb_dict,
        "lm_head": head_dict,
        "emb_qspec": emb_qspec,
        "head_qspec": head_qspec,
        "mtp": mtp_weights,
        "mtp_dtypes": mtp_dtypes,
        "qspecs": qspecs,
        "mtp_src_prefix": mtp_src_prefix,
        "mtp_export_prefix": mtp_export_prefix,
        "mtp_shards": mtp_shards,
        "from_donor": from_donor,
        "donor_dir": mtp_source_dir if from_donor else None,
        "norm_around_one": norm_around_one,
    }


class TrainableFlashMTP(nn.Module):
    """Full trainable FlashMTP supporting arbitrary Qwen4 shard layouts, prefixes, norms, and stripped donor fallback."""

    def __init__(
        self,
        model_dir: Path = MODEL_DIR,
        *,
        fc_mode: str = "full",
        hc_mode: str = "full",
        attn_mode: str = "full",
        shared_mode: str = "full",
        gate_trainable: bool = True,
        norm_trainable: bool = True,
        lora_rank: int = 64,
        use_ste: bool = True,
        donor_mtp_dir: Path | None = None,
    ) -> None:
        super().__init__()
        from tensorfold.families.qwen4_exp.draft_head import cut_head, draft_ids

        resolved = resolve_checkpoint_mtp_tensors(model_dir, donor_mtp_dir=donor_mtp_dir)
        cfg = resolved["cfg"]
        self.model_dir = Path(model_dir)
        self.cfg = cfg
        self.streams = cfg.hc_count
        self.dims = cfg.hidden_size
        self.__dict__["_resolved"] = resolved

        emb_qs = resolved["emb_qspec"]
        if emb_qs is not None:
            emb = nn.QuantizedEmbedding(cfg.vocab_size, cfg.hidden_size, group_size=emb_qs[0], bits=emb_qs[1])
            emb.load_weights([(k, v) for k, v in resolved["emb"].items()], strict=True)
        else:
            emb = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
            emb.load_weights([("weight", resolved["emb"]["weight"])], strict=True)

        head_qs = resolved["head_qspec"]
        if head_qs is not None:
            lm_head = nn.QuantizedLinear(cfg.hidden_size, cfg.vocab_size, bias=False,
                                         group_size=head_qs[0], bits=head_qs[1])
            lm_head.load_weights([(k, v) for k, v in resolved["lm_head"].items()], strict=True)
        else:
            lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
            lm_head.load_weights([("weight", resolved["lm_head"]["weight"])], strict=True)
        mx.eval(emb.parameters(), lm_head.parameters())

        d_ids = draft_ids()
        if isinstance(lm_head, nn.QuantizedLinear):
            d_head = cut_head(lm_head, d_ids)
        else:
            d_head = nn.Linear(cfg.hidden_size, len(d_ids), bias=False)
            d_head.weight = lm_head.weight[mx.array(d_ids.astype(np.int32))]
            mx.eval(d_head.parameters())
        tok_to_draft = np.full(cfg.vocab_size, -1, dtype=np.int32)
        tok_to_draft[d_ids.astype(np.int64)] = np.arange(len(d_ids), dtype=np.int32)

        self.__dict__["_embed"] = emb
        self.__dict__["_lm_head"] = lm_head
        self.__dict__["_draft_head"] = d_head
        self.__dict__["_draft_ids_np"] = d_ids.astype(np.int32)
        self.__dict__["_draft_ids_mx"] = mx.array(d_ids.astype(np.int32))
        self.__dict__["_tok_to_draft_np"] = tok_to_draft

        mw = resolved["mtp"]
        qspecs = resolved["qspecs"]
        gs_fe, b_fe = qspecs.get("fc_embedding", (cfg.group_size, cfg.bits))
        gs_fh, b_fh = qspecs.get("fc_hidden", (cfg.group_size, cfg.bits))

        self.pre_fc_norm_embedding = DeltaCenteredRMSNorm(
            mw["pre_fc_norm_embedding.weight"], cfg.rms_norm_eps, trainable=norm_trainable
        )
        self.pre_fc_norm_hidden = DeltaCenteredRMSNorm(
            mw["pre_fc_norm_hidden.weight"], cfg.rms_norm_eps, trainable=norm_trainable
        )
        self.fc_embedding = DeltaQ4Linear(
            mw["fc_embedding.weight"], mw["fc_embedding.scales"], mw["fc_embedding.biases"],
            group_size=gs_fe, bits=b_fe, mode=fc_mode, use_ste=use_ste, lora_rank=lora_rank,
        )
        self.fc_hidden = DeltaQ4Linear(
            mw["fc_hidden.weight"], mw["fc_hidden.scales"], mw["fc_hidden.biases"],
            group_size=gs_fh, bits=b_fh, mode=fc_mode, use_ste=use_ste, lora_rank=lora_rank,
        )
        self.attn_hc = TrainableHyperConnection(
            mw, "layers.0.attn_hyper_connection", cfg, combine=True,
            mode=hc_mode, norm_trainable=norm_trainable, use_ste=use_ste, lora_rank=lora_rank, qspecs=qspecs,
        )
        self.self_attn = TrainableSparseAttention(
            mw, "layers.0.self_attn", cfg,
            attn_mode=attn_mode, norm_trainable=norm_trainable, use_ste=use_ste, lora_rank=lora_rank, qspecs=qspecs,
        )
        self.mlp_hc = TrainableHyperConnection(
            mw, "layers.0.mlp_hyper_connection", cfg, combine=True,
            mode=hc_mode, norm_trainable=norm_trainable, use_ste=use_ste, lora_rank=lora_rank, qspecs=qspecs,
        )
        self.mlp = TrainableSparseMoE(
            mw, "layers.0.mlp", cfg,
            shared_mode=shared_mode, gate_trainable=gate_trainable, use_ste=use_ste, lora_rank=lora_rank, qspecs=qspecs,
        )
        self.out_mixer = TrainableHyperConnection(
            mw, "hyper_connection_mixer", cfg, combine=False,
            mode=hc_mode, norm_trainable=norm_trainable, use_ste=use_ste, lora_rank=lora_rank, qspecs=qspecs,
        )
        mx.eval(self.parameters())

    def set_ste(self, enabled: bool) -> None:
        for _, m in self.named_modules():
            if isinstance(m, DeltaQ4Linear):
                m.use_ste = enabled

    def _combine_in(self, token_ids: mx.array, streams: mx.array) -> mx.array:
        """token_ids: [L], streams: [L, 8192] -> x: [1, L, 8192]."""
        L, wide = streams.shape
        emb = self._embed(token_ids)                                                        # [L, 2048]
        e = self.fc_embedding(self.pre_fc_norm_embedding(emb))                              # [L, 2048]
        hs = self.fc_hidden(self.pre_fc_norm_hidden(streams).reshape(L, self.streams, self.dims))
        return (e[:, None, :] + hs).reshape(1, L, wide)

    def forward_multistep(
        self,
        tokens: mx.array,
        base_streams: mx.array,
        anchor_start: int,
        num_steps: int = 4,
        detach_prompt_kv: bool = False,
        detach_between_steps: bool = False,
    ) -> tuple[list[mx.array], list[mx.array]]:
        """Run exact parallel multi-step chained MTP rollout for k = 1 .. num_steps.

        Args:
            tokens: int32 [L] full sequence (prompt + gen)
            base_streams: bf16 [L - 1, 8192]
            anchor_start: first anchor index i to compute k >= 2 chains & return outputs from (e.g. P - 1)
            num_steps: K (e.g. 4)
        Returns:
            mixed_list: list of length K; entry k-1 has shape [N_k, 2048] for anchors i = anchor_start .. L-2-k
            stream_list: list of length K; entry k-1 has shape [N_k, 8192]
        """
        L = int(tokens.shape[0])
        T_all = L - 1

        q4_mods = [m for _, m in self.named_modules() if isinstance(m, DeltaQ4Linear) and m.mode != "frozen"]
        for m in q4_mods:
            m.cache_step_weight()
        try:
            # --- Pass 1 (k = 1) over all positions 0 .. L-2 ---
            x1 = self._combine_in(tokens[1:L], base_streams)             # [1, T_all, 8192]
            m_a, inj_a = self.attn_hc(x1)
            attn_out, k1, v1 = self.self_attn.forward_pass1(m_a)
            h1 = _write_back(x1, attn_out, inj_a)
            m_m, inj_m = self.mlp_hc(h1)
            s1_full = _write_back(h1, self.mlp(m_m), inj_m)              # [1, T_all, 8192]

            # Valid k=1 anchors for prediction: i in [anchor_start, L - 2) -> N_1 = (L - 2) - anchor_start
            N_1 = (L - 2) - anchor_start
            s1_win = s1_full[:, anchor_start : anchor_start + N_1, :]
            mixed_1 = self.out_mixer(s1_win)[0]                          # [N_1, 2048]

            mixed_list = [mixed_1]
            stream_list = [s1_win[0]]

            if detach_prompt_kv:
                k1_use = mx.stop_gradient(k1)
                v1_use = mx.stop_gradient(v1)
            else:
                k1_use, v1_use = k1, v1

            chain_ks: list[mx.array] = []
            chain_vs: list[mx.array] = []
            prev_streams = s1_win[0]                                     # [N_1, 8192]

            for k in range(2, num_steps + 1):
                N_k = (L - 1 - k) - anchor_start
                if N_k <= 0:
                    break
                in_streams = mx.stop_gradient(prev_streams[:N_k]) if detach_between_steps else prev_streams[:N_k]
                in_toks = tokens[anchor_start + k : anchor_start + k + N_k]
                xk = self._combine_in(in_toks, in_streams)               # [1, N_k, 8192]
                m_a, inj_a = self.attn_hc(xk)
                attn_out, kk, vk = self.self_attn.forward_pass_k(
                    m_a, k1_use, v1_use, chain_ks, chain_vs, anchor_start=anchor_start, step_k=k
                )
                hk = _write_back(xk, attn_out, inj_a)
                m_m, inj_m = self.mlp_hc(hk)
                sk = _write_back(hk, self.mlp(m_m), inj_m)               # [1, N_k, 8192]
                mk = self.out_mixer(sk)[0]                               # [N_k, 2048]

                mixed_list.append(mk)
                stream_list.append(sk[0])
                chain_ks.append(mx.stop_gradient(kk) if detach_between_steps else kk)
                chain_vs.append(mx.stop_gradient(vk) if detach_between_steps else vk)
                prev_streams = sk[0]

            return mixed_list, stream_list
        finally:
            for m in q4_mods:
                m.clear_step_weight()

    def draft_logits(self, mixed: mx.array) -> mx.array:
        return self._draft_head(mixed)

    def collect_export_weights(self) -> dict[str, mx.array]:
        """Return dict of updated mtp.* tensors matching checkpoint prefix, norm convention, and dtypes."""
        res = self._resolved
        prefix = res["mtp_export_prefix"].rstrip(".")
        norm_plus_one = 1.0 if res["norm_around_one"] else 0.0
        dtypes = res["mtp_dtypes"]
        out: dict[str, mx.array] = {}

        def put_norm(key: str, mod: DeltaCenteredRMSNorm):
            short = f"{key}.weight"
            w = mod.effective_weight().astype(mx.float32)
            if norm_plus_one:
                w = w + 1.0
            out[f"{prefix}.{short}"] = w.astype(dtypes.get(short, mx.float32))

        def put_bf16(key: str, mod: DeltaBF16Linear):
            short = f"{key}.weight"
            out[f"{prefix}.{short}"] = mod.effective_weight().astype(dtypes.get(short, mx.bfloat16))

        def put_q4(key: str, mod: DeltaQ4Linear):
            wq, s, b = mod.export_quantized()
            out[f"{prefix}.{key}.weight"] = wq
            out[f"{prefix}.{key}.scales"] = s
            out[f"{prefix}.{key}.biases"] = b

        def put_hc(key: str, mod: TrainableHyperConnection):
            put_norm(f"{key}.hc_norm", mod.hc_norm)
            put_q4(f"{key}.input_mix_weight_down", mod.input_mix_weight_down)
            put_q4(f"{key}.input_mix_weight_up", mod.input_mix_weight_up)
            if mod.combine:
                put_q4(f"{key}.block_inject_weight", mod.block_inject_weight)

        put_norm("pre_fc_norm_embedding", self.pre_fc_norm_embedding)
        put_norm("pre_fc_norm_hidden", self.pre_fc_norm_hidden)
        put_q4("fc_embedding", self.fc_embedding)
        put_q4("fc_hidden", self.fc_hidden)
        put_hc("layers.0.attn_hyper_connection", self.attn_hc)
        put_q4("layers.0.self_attn.q_proj", self.self_attn.q_proj)
        put_q4("layers.0.self_attn.k_proj", self.self_attn.k_proj)
        put_q4("layers.0.self_attn.v_proj", self.self_attn.v_proj)
        put_q4("layers.0.self_attn.o_proj", self.self_attn.o_proj)
        put_norm("layers.0.self_attn.q_norm", self.self_attn.q_norm)
        put_norm("layers.0.self_attn.k_norm", self.self_attn.k_norm)
        put_hc("layers.0.mlp_hyper_connection", self.mlp_hc)
        put_bf16("layers.0.mlp.gate", self.mlp.gate)
        put_bf16("layers.0.mlp.shared_expert_gate", self.mlp.shared_expert_gate)
        put_q4("layers.0.mlp.shared_expert.gate_proj", self.mlp.shared_gate_proj)
        put_q4("layers.0.mlp.shared_expert.up_proj", self.mlp.shared_up_proj)
        put_q4("layers.0.mlp.shared_expert.down_proj", self.mlp.shared_down_proj)
        put_hc("hyper_connection_mixer", self.out_mixer)
        mx.eval(list(out.values()))
        return out

    def export_checkpoint(self, out_dir: Path) -> Path:
        """Export lightweight checkpoint: symlinks all non-MTP shards/files, writes ONLY mtp.* shard(s)."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        res = self._resolved
        updated = self.collect_export_weights()
        from_donor = bool(res["from_donor"])
        rewrite_shards = set(res["mtp_shards"])

        skip_names = set(rewrite_shards)
        if from_donor:
            skip_names.add("model.safetensors.index.json")

        for src in sorted(self.model_dir.iterdir()):
            dst = out_dir / src.name
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            if src.name in skip_names:
                continue
            os.symlink(src, dst)

        if from_donor:
            prefix = res["mtp_export_prefix"].rstrip(".")
            norm_plus_one = 1.0 if res["norm_around_one"] else 0.0
            full_mtp: dict[str, mx.array] = {}
            for short, v in res["mtp"].items():
                key = f"{prefix}.{short}"
                if key in updated:
                    full_mtp[key] = updated[key]
                else:
                    val = v
                    if norm_plus_one and short in (
                        "layers.0.self_attn.indexer.q_layernorm.weight",
                        "layers.0.self_attn.indexer.k_layernorm.weight",
                    ):
                        val = (val.astype(mx.float32) + 1.0).astype(res["mtp_dtypes"].get(short, mx.float32))
                    full_mtp[key] = val
            mx.eval(list(full_mtp.values()))
            mtp_fname = "model-mtp.safetensors"
            mx.save_safetensors(str(out_dir / mtp_fname), full_mtp)
            wmap = dict(res["key_map"])
            for k in full_mtp:
                wmap[k] = mtp_fname
            idx_obj = dict(res["index_json"] or {"metadata": {}, "weight_map": {}})
            idx_obj["weight_map"] = wmap
            (out_dir / "model.safetensors.index.json").write_text(json.dumps(idx_obj, indent=2))
            return out_dir

        key_map = res["key_map"]
        by_shard: dict[str, dict[str, mx.array]] = {s: {} for s in rewrite_shards}
        for k, v in updated.items():
            shard = key_map.get(k)
            if shard is None:
                raise KeyError(f"Export key {k} missing from checkpoint weight map")
            by_shard[shard][k] = v

        for shard_name, patch in by_shard.items():
            w_shard = mx.load(str(self.model_dir / shard_name), stream=mx.cpu)
            for k, v in patch.items():
                assert k in w_shard, f"Unexpected key {k} in {shard_name}"
                assert tuple(v.shape) == tuple(w_shard[k].shape), f"Shape mismatch {k}: {v.shape} vs {w_shard[k].shape}"
                if v.dtype != w_shard[k].dtype:
                    v = v.astype(w_shard[k].dtype)
                w_shard[k] = v
            mx.eval(list(w_shard.values()))
            dst_shard = out_dir / shard_name
            if dst_shard.exists() or dst_shard.is_symlink():
                dst_shard.unlink()
            mx.save_safetensors(str(dst_shard), w_shard)
        return out_dir


def evaluate_fast_multistep(
    mtp: TrainableFlashMTP,
    sequences: list[dict],
    max_k: int = 5,
    use_ste_eval: bool = True,
) -> dict:
    """Fast exact teacher-forced + exact free-running prefix acceptance evaluation using TrainableFlashMTP!

    Note: Because event A_k (drafts 1..k-1 all accepted) guarantees input tokens at steps 1..k equal true
    tokens, the parallel teacher-forced forward pass computes the EXACT predictions at every step k
    conditioned on drafts 1..k-1 matching! Thus prefix_hit[k] = AND_{j=1..k} (pred_j == gt_j) is
    100% MATHEMATICALLY IDENTICAL to free-running chained speculative decoding!
    """
    prev_ste = []
    for _, m in mtp.named_modules():
        if isinstance(m, DeltaQ4Linear):
            prev_ste.append((m, m.use_ste))
            m.use_ste = use_ste_eval

    prefix_hits = [0] * max_k
    prefix_total = [0] * max_k
    cond_hits = [0] * max_k
    cond_total = [0] * max_k
    tf_hits = [0] * max_k
    tf_total = [0] * max_k
    s_cos_sum = [0.0] * max_k
    s_cos_cnt = [0] * max_k
    m_cos_sum = [0.0] * max_k

    per_seq = []

    try:
        for seq in sequences:
            tokens_np = seq["tokens"]
            P = seq["prompt_len"]
            tokens_mx = mx.array(tokens_np, dtype=mx.int32)
            base_streams = mx.array(seq["base_streams_bf16"]).view(mx.bfloat16)
            base_mixed = mx.array(seq["base_mixed_bf16"]).view(mx.bfloat16)
            anchor_start = max(0, P - 1)

            # Note: for long contexts > 2048, we slice or evaluate full if <= 4500.
            # Pass 1 uses FlashAttention SDPA; for Pass k (k>=2) we compute over anchor window N_k (~150-255).
            mixed_list, stream_list = mtp.forward_multistep(
                tokens_mx, base_streams, anchor_start=anchor_start, num_steps=max_k,
                detach_prompt_kv=True, detach_between_steps=True,
            )

            # Collect greedy predictions from draft_head for each step k
            preds_per_k = []
            for k_idx, mk in enumerate(mixed_list):
                logits = mtp.draft_logits(mk)                     # [N_k, 79616]
                best_idx = mx.argmax(logits, axis=-1)             # [N_k]
                pred_ids = mtp._draft_ids_mx[best_idx]
                mx.eval(pred_ids)
                preds_per_k.append(np.array(pred_ids, dtype=np.int32))

                # Hidden-state cosine vs true base_streams[i+k] / base_mixed[i+k]
                k_step = k_idx + 1
                N_k = int(mk.shape[0])
                bs_tgt = base_streams[anchor_start + k_step : anchor_start + k_step + N_k].astype(mx.float32)
                bm_tgt = base_mixed[anchor_start + k_step : anchor_start + k_step + N_k].astype(mx.float32)
                s_vec = stream_list[k_idx].astype(mx.float32)
                m_vec = mk.astype(mx.float32)
                sc = mx.sum(s_vec * bs_tgt, axis=-1) / (mx.linalg.norm(s_vec, axis=-1) * mx.linalg.norm(bs_tgt, axis=-1) + 1e-8)
                mc = mx.sum(m_vec * bm_tgt, axis=-1) / (mx.linalg.norm(m_vec, axis=-1) * mx.linalg.norm(bm_tgt, axis=-1) + 1e-8)
                mx.eval(sc, mc)
                s_cos_sum[k_idx] += float(mx.sum(sc).item())
                m_cos_sum[k_idx] += float(mx.sum(mc).item())
                s_cos_cnt[k_idx] += N_k

            # Exact equivalence theorem: draft k matches free-running IFF drafts 1..k ALL match teacher-forced!
            N_1 = len(preds_per_k[0]) if preds_per_k else 0
            seq_pref_hits = [0] * max_k
            seq_pref_tot = [0] * max_k
            seq_acc_lens = []
            for w in range(N_1):
                i = anchor_start + w
                matched = True
                acc_len = 0
                for k_idx in range(len(preds_per_k)):
                    if w >= len(preds_per_k[k_idx]):
                        break
                    gt = int(tokens_np[i + k_idx + 2])
                    pred = int(preds_per_k[k_idx][w])
                    hit = (pred == gt)
                    tf_total[k_idx] += 1
                    if hit:
                        tf_hits[k_idx] += 1
                    prefix_total[k_idx] += 1
                    seq_pref_tot[k_idx] += 1
                    if matched:
                        cond_total[k_idx] += 1
                        if hit:
                            cond_hits[k_idx] += 1
                            prefix_hits[k_idx] += 1
                            seq_pref_hits[k_idx] += 1
                            acc_len = k_idx + 1
                        else:
                            matched = False
                seq_acc_lens.append(acc_len)

            seq_e_acc = {
                f"K={K}": round(sum(seq_pref_hits[j] / max(seq_pref_tot[j], 1) for j in range(K)), 3)
                for K in range(1, max_k + 1)
            }
            per_seq.append({
                "id": seq["id"],
                "E_acc": seq_e_acc,
                "prefix_pct": [round(100.0 * seq_pref_hits[j] / max(seq_pref_tot[j], 1), 1) for j in range(max_k)],
            })
    finally:
        for m, prev in prev_ste:
            m.use_ste = prev

    per_k = []
    for k_idx in range(max_k):
        per_k.append({
            "k": k_idx + 1,
            "prefix_pct": round(100.0 * prefix_hits[k_idx] / max(prefix_total[k_idx], 1), 2),
            "cond_pct": round(100.0 * cond_hits[k_idx] / max(cond_total[k_idx], 1), 2),
            "tf_pct": round(100.0 * tf_hits[k_idx] / max(tf_total[k_idx], 1), 2),
            "stream_cos": round(s_cos_sum[k_idx] / max(s_cos_cnt[k_idx], 1), 4),
            "mixed_cos": round(m_cos_sum[k_idx] / max(s_cos_cnt[k_idx], 1), 4),
        })
    e_acc = {
        f"K={K}": round(sum(prefix_hits[j] / max(prefix_total[j], 1) for j in range(K)), 3)
        for K in range(1, max_k + 1)
    }
    return {"per_k": per_k, "E_acc": e_acc, "per_seq": per_seq}


def load_packed_split(path: Path) -> list[dict]:
    d = np.load(path, allow_pickle=False)
    meta = json.loads(str(d["meta_json"]))
    tokens = d["tokens"]
    streams = d["base_streams_bf16"]
    mixed = d["base_mixed_bf16"]
    seqs = []
    for m in meta:
        seqs.append({
            "id": m["id"],
            "category": m["category"],
            "prompt_len": m["prompt_len"],
            "gen_len": m["gen_len"],
            "tokens": tokens[m["tok_start"]:m["tok_end"]],
            "base_streams_bf16": streams[m["st_start"]:m["st_end"]],
            "base_mixed_bf16": mixed[m["st_start"]:m["st_end"]],
        })
    return seqs


def load_eval_workloads(path: Path) -> list[dict]:
    d = np.load(path, allow_pickle=False)
    seqs = []
    for wid in ("code_algo", "math_reason", "tech_prose", "long_ctx_qa"):
        p = d[f"{wid}_prompt_ids"]
        g = d[f"{wid}_gen_ids"]
        seqs.append({
            "id": wid,
            "category": wid,
            "prompt_len": int(len(p)),
            "gen_len": int(len(g)),
            "tokens": np.concatenate([p, g]).astype(np.int32),
            "base_streams_bf16": d[f"{wid}_base_streams_bf16"],
            "base_mixed_bf16": d[f"{wid}_base_mixed_bf16"],
        })
    return seqs
