"""Generate teacher trajectories (tokens + base_streams_bf16 + base_mixed_bf16) for MTP self-distillation."""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np


def _to_bf16_u16(arr: mx.array) -> np.ndarray:
    bf = arr.astype(mx.bfloat16) if arr.dtype != mx.bfloat16 else arr
    mx.eval(bf)
    return np.array(bf.view(mx.uint16), dtype=np.uint16, copy=True)


def _greedy_next(runtime: Any, mixed: mx.array) -> mx.array:
    """Return [N] int32 greedy next-token IDs for mixed [1, N, D] using fast certified head when present."""

    exact_fn = getattr(runtime, "head_greedy_exact", None)
    if callable(exact_fn):
        res = exact_fn(mixed)
        if res is not None:
            return res.reshape(-1)
    logits = runtime.head(mixed).reshape(-1, runtime.model.lm_head.weight.shape[0]
                                        if hasattr(runtime.model.lm_head, "weight") else runtime.args.vocab_size)
    return mx.argmax(logits, axis=-1).reshape(-1)


def apply_lora_adapter_to_runtime(runtime: Any, adapter_path: Path | str, *, scale: float | None = None) -> int:
    """Fuse MLX LoRA weights (`*.lora_a`, `*.lora_b`) into `runtime.model`, then refresh `FusedDecode`."""

    ap = Path(adapter_path)
    cfg_scale = scale
    if ap.is_dir():
        cfg_file = ap / "adapter_config.json"
        if cfg_file.is_file():
            acfg = json.loads(cfg_file.read_text())
            if cfg_scale is None:
                cfg_scale = float(acfg.get("lora_parameters", {}).get("scale", acfg.get("scale", 2.0)))
        weights_file = ap / "adapters.safetensors"
    else:
        weights_file = ap
    if cfg_scale is None:
        cfg_scale = 2.0
    if not weights_file.is_file():
        raise FileNotFoundError(f"Adapter safetensors not found: {weights_file}")

    raw = mx.load(str(weights_file), stream=mx.cpu)
    mx.eval(list(raw.values()))
    pairs: dict[str, dict[str, mx.array]] = {}
    for key, val in raw.items():
        if key.endswith(".lora_a") or key.endswith(".lora_b"):
            stem, part = key.rsplit(".", 1)
            norm_stem = stem[len("language_model."):] if stem.startswith("language_model.") else stem
            pairs.setdefault(norm_stem, {})[part] = val

    modules = {name: mod for name, mod in runtime.model.named_modules()}
    updated = 0
    for stem, ab in pairs.items():
        if "lora_a" not in ab or "lora_b" not in ab:
            continue
        mod = modules.get(stem)
        if mod is None and not stem.startswith("model."):
            mod = modules.get(f"model.{stem}")
        if mod is None:
            continue
        a, b = ab["lora_a"].astype(mx.float32), ab["lora_b"].astype(mx.float32)
        # MLX LoRA stores a:[r, in] or [E, r, in], b:[out, r] or [E, out, r]
        delta = (b @ a) if b.ndim == 2 else (b.transpose(0, 2, 1) @ a if a.shape[-2] != b.shape[-1] else b @ a)
        if isinstance(mod, nn.QuantizedLinear):
            w0 = mx.dequantize(mod.weight, mod.scales, mod.biases,
                               group_size=mod.group_size, bits=mod.bits, dtype=mx.float32)
            w1 = (w0 + float(cfg_scale) * delta).astype(mx.bfloat16)
            wq, s, bi = mx.quantize(w1, group_size=mod.group_size, bits=mod.bits)
            mod.weight, mod.scales, mod.biases = wq, s, bi
            mx.eval(mod.weight, mod.scales, mod.biases)
            updated += 1
        elif hasattr(mod, "weight"):
            mod.weight = (mod.weight.astype(mx.float32) + float(cfg_scale) * delta).astype(mod.weight.dtype)
            mx.eval(mod.weight)
            updated += 1

    if updated > 0 and getattr(runtime, "fused", None) is not None:
        from tensorfold.families.qwen4_exp.decode import FusedDecode, _lane

        _lane.clear()
        runtime.fused = FusedDecode(runtime.model)
        runtime.model.__dict__["fused"] = runtime.fused
        runtime.release_rounds()
    return updated


def extract_teacher_states(
    runtime: Any,
    full_tokens: list[int] | np.ndarray,
    *,
    chunk_size: int = 2048,
) -> tuple[np.ndarray, np.ndarray]:
    """Run teacher forward on ``full_tokens[:-1]`` returning ``(base_streams_bf16, base_mixed_bf16)`` uint16 views."""

    arr = np.asarray(full_tokens, dtype=np.int32).reshape(-1)
    if arr.size < 2:
        raise ValueError("extract_teacher_states requires at least 2 tokens")
    inp = arr[:-1]
    cache = runtime.model.make_cache()
    streams_parts: list[mx.array] = []
    mixed_parts: list[mx.array] = []
    for begin in range(0, len(inp), chunk_size):
        chunk = inp[begin : min(len(inp), begin + chunk_size)]
        mixed = runtime.hidden(chunk, cache)
        streams = runtime.last_streams
        mx.eval(mixed, streams)
        mixed_parts.append(mixed[0].astype(mx.bfloat16))
        streams_parts.append(streams.astype(mx.bfloat16))
    full_streams = mx.concatenate(streams_parts, axis=0) if len(streams_parts) > 1 else streams_parts[0]
    full_mixed = mx.concatenate(mixed_parts, axis=0) if len(mixed_parts) > 1 else mixed_parts[0]
    res = (_to_bf16_u16(full_streams), _to_bf16_u16(full_mixed))
    runtime.release_rounds()
    return res


def _prefill_prompt(runtime: Any, prompt_ids: np.ndarray, eos_ids: set[int], max_tokens: int) -> dict[str, Any]:
    cache = runtime.model.make_cache()
    chunk_size = 2048
    streams_parts: list[mx.array] = []
    mixed_parts: list[mx.array] = []
    last_mixed = None
    for begin in range(0, len(prompt_ids), chunk_size):
        chunk = prompt_ids[begin : min(len(prompt_ids), begin + chunk_size)]
        mixed = runtime.hidden(chunk, cache)
        streams = runtime.last_streams
        mx.eval(mixed, streams)
        mixed_parts.append(mixed[0].astype(mx.bfloat16))
        streams_parts.append(streams.astype(mx.bfloat16))
        last_mixed = mixed[:, -1:]
    nxt = int(_greedy_next(runtime, last_mixed).reshape(-1)[0].item())
    gen_ids = [nxt]
    finished = (nxt in eos_ids) or (max_tokens <= 1)
    return {
        "prompt_ids": prompt_ids,
        "cache": cache,
        "gen_ids": gen_ids,
        "streams_parts": streams_parts,
        "mixed_parts": mixed_parts,
        "max_tokens": max_tokens,
        "finished": finished,
    }


def _finalize_item(prompt_ids: np.ndarray, gen_ids: list[int], streams_parts: list[mx.array],
                   mixed_parts: list[mx.array]) -> dict[str, Any]:
    full_streams = mx.concatenate(streams_parts, axis=0) if len(streams_parts) > 1 else streams_parts[0]
    full_mixed = mx.concatenate(mixed_parts, axis=0) if len(mixed_parts) > 1 else mixed_parts[0]
    return {
        "prompt_ids": np.asarray(prompt_ids, dtype=np.int32),
        "gen_ids": np.asarray(gen_ids, dtype=np.int32),
        "base_streams_bf16": _to_bf16_u16(full_streams),
        "base_mixed_bf16": _to_bf16_u16(full_mixed),
    }


def rollout_one(runtime: Any, tok: Any, eos_ids: set[int], prompt: str, max_tokens: int) -> dict[str, Any]:
    """Single-sequence greedy teacher rollout collecting exact aligned prefill+decode hidden states."""

    p_ids = np.asarray(tok.encode(prompt, add_special_tokens=False), dtype=np.int32)
    state = _prefill_prompt(runtime, p_ids, eos_ids, int(max_tokens))
    cache = state["cache"]
    gen_ids: list[int] = state["gen_ids"]
    streams_parts: list[mx.array] = state["streams_parts"]
    mixed_parts: list[mx.array] = state["mixed_parts"]

    if not state["finished"]:
        s_steps: list[mx.array] = []
        m_steps: list[mx.array] = []
        while len(gen_ids) < int(max_tokens):
            cur = np.array([gen_ids[-1]], dtype=np.int64)
            mixed = runtime.hidden(cur, cache)
            streams = runtime.last_streams
            tok_arr = _greedy_next(runtime, mixed)
            mx.eval(mixed, streams, tok_arr)
            m_steps.append(mixed[0].astype(mx.bfloat16))
            s_steps.append(streams.astype(mx.bfloat16))
            nxt = int(tok_arr.reshape(-1)[0].item())
            gen_ids.append(nxt)
            if nxt in eos_ids:
                break
        if m_steps:
            mixed_parts.extend(m_steps)
            streams_parts.extend(s_steps)

    out = _finalize_item(p_ids, gen_ids, streams_parts, mixed_parts)
    runtime.release_rounds()
    return out


def rollout_batched(
    runtime: Any,
    tok: Any,
    eos_ids: set[int],
    specs: list[dict[str, Any]],
    *,
    batch_size: int = 8,
    max_tokens: int | None = None,
    log_prefix: str = "rollout",
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Generate teacher trajectories concurrently across up to ``batch_size`` streams via ``hidden_multi``."""

    results: list[tuple[dict[str, Any], dict[str, Any]]] = []
    if not specs:
        return results
    if runtime.fused is None or batch_size <= 1:
        for spec in specs:
            mt = int(max_tokens if max_tokens is not None else spec.get("max_tokens", 128))
            results.append((spec, rollout_one(runtime, tok, eos_ids, spec["prompt"], mt)))
        return results

    # Keep long-context prompts solo to bound KV memory inside 48 GiB unified RAM
    encoded = []
    for spec in specs:
        p_ids = np.asarray(tok.encode(spec["prompt"], add_special_tokens=False), dtype=np.int32)
        mt = int(max_tokens if max_tokens is not None else spec.get("max_tokens", 128))
        encoded.append((spec, p_ids, mt))

    long_items = [x for x in encoded if len(x[1]) > 1024]
    short_items = [x for x in encoded if len(x[1]) <= 1024]
    t0 = time.perf_counter()
    tot_gen = 0

    for spec, p_ids, mt in long_items:
        traj = rollout_one(runtime, tok, eos_ids, spec["prompt"], mt)
        results.append((spec, traj))
        tot_gen += len(traj["gen_ids"])
        gc.collect()
        mx.clear_cache()

    for b0 in range(0, len(short_items), batch_size):
        group = short_items[b0 : b0 + batch_size]
        states = []
        for spec, p_ids, mt in group:
            st = _prefill_prompt(runtime, p_ids, eos_ids, mt)
            st["spec"] = spec
            states.append(st)
        active = [s for s in states if not s["finished"]]
        while active:
            if len(active) == 1:
                s = active[0]
                mixed = runtime.hidden(np.array([s["gen_ids"][-1]], dtype=np.int64), s["cache"])
                streams = runtime.last_streams
                tok_arr = _greedy_next(runtime, mixed)
                mx.eval(mixed, streams, tok_arr)
                s["mixed_parts"].append(mixed[0].astype(mx.bfloat16))
                s["streams_parts"].append(streams.astype(mx.bfloat16))
                nxt = int(tok_arr.reshape(-1)[0].item())
                s["gen_ids"].append(nxt)
                if nxt in eos_ids or len(s["gen_ids"]) >= s["max_tokens"]:
                    s["finished"] = True
            else:
                in_toks = [[s["gen_ids"][-1]] for s in active]
                in_caches = [s["cache"] for s in active]
                mixed = runtime.hidden_multi(in_toks, in_caches)
                streams = runtime.last_streams
                tok_arr = _greedy_next(runtime, mixed)
                mx.eval(mixed, streams, tok_arr)
                m_slice = mixed[0].astype(mx.bfloat16)
                s_slice = streams.astype(mx.bfloat16)
                next_ids = [int(t) for t in tok_arr.reshape(-1).tolist()]
                for j, (s, nxt) in enumerate(zip(active, next_ids)):
                    s["mixed_parts"].append(m_slice[j : j + 1])
                    s["streams_parts"].append(s_slice[j : j + 1])
                    s["gen_ids"].append(nxt)
                    if nxt in eos_ids or len(s["gen_ids"]) >= s["max_tokens"]:
                        s["finished"] = True
            active = [s for s in states if not s["finished"]]

        for st in states:
            traj = _finalize_item(st["prompt_ids"], st["gen_ids"], st["streams_parts"], st["mixed_parts"])
            tot_gen += len(traj["gen_ids"])
            results.append((st["spec"], traj))
        runtime.release_rounds()
        del states
        gc.collect()
        mx.clear_cache()
        elapsed = max(1e-6, time.perf_counter() - t0)
        print(
            f"  [{log_prefix}] {len(results):3d}/{len(specs)} seqs | cum_gen={tot_gen} toks | {tot_gen / elapsed:.1f} gen tok/s",
            flush=True,
        )

    order = {spec["id"]: idx for idx, spec in enumerate(specs)}
    results.sort(key=lambda item: order.get(item[0]["id"], 0))
    return results


def save_split(out_path: Path, items: list[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    """Pack trajectories into the exact ``.npz`` format read by ``mtp_core.load_packed_split``."""

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tok_parts: list[np.ndarray] = []
    st_parts: list[np.ndarray] = []
    mx_parts: list[np.ndarray] = []
    meta: list[dict[str, Any]] = []
    tok_off = 0
    st_off = 0
    total_prompt = 0
    total_gen = 0

    for idx, (spec, traj) in enumerate(items):
        p = np.asarray(traj["prompt_ids"], dtype=np.int32).reshape(-1)
        g = np.asarray(traj["gen_ids"], dtype=np.int32).reshape(-1)
        bs = np.asarray(traj["base_streams_bf16"], dtype=np.uint16)
        bm = np.asarray(traj["base_mixed_bf16"], dtype=np.uint16)
        seq = np.concatenate([p, g]).astype(np.int32)
        expected_rows = len(seq) - 1
        assert bs.shape[0] == expected_rows and bm.shape[0] == expected_rows, (
            f"Teacher state length mismatch for {spec.get('id', idx)}: "
            f"bs={bs.shape[0]} bm={bm.shape[0]} expected={expected_rows}"
        )
        tok_parts.append(seq)
        st_parts.append(bs)
        mx_parts.append(bm)
        meta.append({
            "id": str(spec.get("id", f"seq_{idx:04d}")),
            "category": str(spec.get("category", "general")),
            "prompt_len": int(len(p)),
            "gen_len": int(len(g)),
            "tok_start": int(tok_off),
            "tok_end": int(tok_off + len(seq)),
            "st_start": int(st_off),
            "st_end": int(st_off + expected_rows),
        })
        tok_off += len(seq)
        st_off += expected_rows
        total_prompt += int(len(p))
        total_gen += int(len(g))

    np.savez(
        out_path,
        meta_json=np.array(json.dumps(meta)),
        tokens=np.concatenate(tok_parts, axis=0) if tok_parts else np.zeros((0,), dtype=np.int32),
        base_streams_bf16=np.concatenate(st_parts, axis=0) if st_parts else np.zeros((0, 8192), dtype=np.uint16),
        base_mixed_bf16=np.concatenate(mx_parts, axis=0) if mx_parts else np.zeros((0, 2048), dtype=np.uint16),
    )
    return {
        "path": str(out_path),
        "seqs": len(items),
        "total_prompt_tokens": total_prompt,
        "total_gen_tokens": total_gen,
    }
