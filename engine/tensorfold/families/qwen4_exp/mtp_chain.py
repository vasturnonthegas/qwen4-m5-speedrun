"""Flash Next's MTP drafts for one stream: the head's step, its draws, and the chain a round queues after its read."""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import mlx.nn as nn

from tensorfold.families.qwen4_exp.model import _write_back
from tensorfold.families.qwen4_exp.mtp_cache import MTPCache


class MTPDrafts:
    """The MTP head's one-stream drafting, mixed into FlashNext (which holds the head, its fused decode and caches)."""

    _draft_head: Any = None
    _draft_ids: Any = None
    _fast_dhead: Any = None
    _draft_qmv: bool = False
    _mtp_fast_step: bool = False
    _depth_mode: str = "stock"
    _conf_tau: float = 0.65
    _conf_p0: float = 0.65
    _conf_keep: float = 0.30
    _conf_keep_low: bool = False
    _conf_burst: int = 1
    use_draft_probs: bool = False

    def _head_config(self) -> Any:
        from dataclasses import replace
        import os as _os

        mtp_topk = int(_os.environ.get("TF_MTP_TOPK", "0") or 0)
        extra = {"num_experts_per_tok": mtp_topk} if mtp_topk > 0 else {}
        return replace(self.args, num_hidden_layers=1, layer_types=["sparse_attention"], ple_layer_ids=[], **extra)

    def _mtp_step(self, tokens: Any, streams: mx.array, mtp_cache: MTPCache,
                  last_only: bool = False) -> tuple[mx.array, mx.array]:
        """MTP on next tokens and residual streams: reference modules for prompts, fused kernels for decode."""

        head = self.mtp
        rows, wide = streams.shape
        dims = wide // head.streams
        if rows <= self.fused_rows:
            # Fuse embedding rows and centred norms, then run both projections through ``project`` (or native qmv).
            from tensorfold.kernels.qwen.flash_next.v1 import embed, hc
            from tensorfold.families.qwen4_exp.decode import project

            eps = self.mtp_fused.eps
            if embed._Q2_EMBED_OPT:
                emb_norm = embed.embed_rms_norm_rows(tokens, self.model.model.embed_tokens, self._mtp_scales[0], eps)
            else:
                emb = embed.embed_rows(tokens, self.model.model.embed_tokens)                      # [n, D]
                emb_norm = embed.rms_norm_rows(emb, self._mtp_scales[0], eps)
            if self._mtp_fast_step and rows <= 4 and isinstance(head.fc_embedding, nn.QuantizedLinear):
                e = head.fc_embedding(emb_norm)
            else:
                e = project(emb_norm, head.fc_embedding)
            normed = embed.rms_norm_rows(streams, self._mtp_scales[1], eps).reshape(rows * head.streams, dims)
            if self._mtp_fast_step and rows == 1 and isinstance(head.fc_hidden, nn.QuantizedLinear):
                hs = head.fc_hidden(normed)
            else:
                hs = project(normed, head.fc_hidden)
            if hc._Q2_HC_OPT and self.mtp_fused.layers[0]["attn_hc"].m5 is not None:
                mixed = self.mtp_fused.run(hs.reshape(rows, wide), None, [mtp_cache],
                                           initial_pending=("add_broadcast", (e,), None))
            else:
                x = (e[:, None, :] + hs.reshape(rows, head.streams, dims)).reshape(rows, wide)
                mixed = self.mtp_fused.run(x, None, [mtp_cache])
            return mixed, self.mtp_fused.last_streams
        ids = tokens.astype(mx.int32) if isinstance(tokens, mx.array) else mx.array(tokens, dtype=mx.int32)
        emb = self.model.model.embed_tokens(ids)                                            # [n, D]
        e = head.fc_embedding(head.pre_fc_norm_embedding(emb))
        hs = head.fc_hidden(head.pre_fc_norm_hidden(streams).reshape(rows, head.streams, dims))
        x = (e[:, None, :] + hs).reshape(rows, wide)
        layer = head.layers[0]
        if not last_only:
            x = layer(x[None], None, mtp_cache)
            return head.hyper_connection_mixer(x), x[0]
        h = last_row_layer(layer, x[None], mtp_cache)
        return head.hyper_connection_mixer(h), h[0]

    def _draft_logits(self, mixed: mx.array) -> tuple[mx.array, Any]:
        """Compute draft logits [R, V_draft] and corresponding token id map (or None for full vocab)."""

        from tensorfold.families.qwen4_exp.decode import project

        x = mixed.reshape(-1, mixed.shape[-1])
        if self._draft_head is not None:
            if self._draft_qmv:
                return self._draft_head(x), self._draft_ids
            return project(x, self._draft_head), self._draft_ids
        return self.head(x[None]).reshape(x.shape[0], -1), None

    def _draft_draw(self, mixed: mx.array, sampling: Any, positions: Any) -> mx.array:
        """Draw lazy uint32 drafts [n] with the target's keyed rule over the cut head's ids or the whole vocabulary."""

        x = mixed.reshape(-1, mixed.shape[-1])
        fast_dh = getattr(self, "_fast_dhead", None)
        if sampling is None and fast_dh is not None:
            return fast_dh.greedy_stage1(x)[0]
        logits, ids = self._draft_logits(mixed)
        if ids is not None:
            from tensorfold.families.qwen4_exp.draft_head import sample as draft_sample

            return draft_sample(logits, ids, sampling, positions)
        from tensorfold.engine.gpu_sampling import sample as gpu_sample

        return gpu_sample(logits, sampling, positions)

    def _draft_draw_with_prob(self, mixed: mx.array, sampling: Any, positions: Any) -> tuple[mx.array, mx.array]:
        """Draw lazy (uint32 drafts [n], uint32 probs_1e6 [n]) using fused Metal 4 argmax+prob when greedy."""

        fast_dh = getattr(self, "_fast_dhead", None)
        if sampling is None and fast_dh is not None and getattr(fast_dh, "_m1_tiled", None) is not None:
            res = fast_dh.greedy_stage1_with_prob(mixed.reshape(-1, mixed.shape[-1]))
            if res is not None:
                return res
        from tensorfold.families.qwen4_exp.draft_head import sample_with_prob

        logits, ids = self._draft_logits(mixed)
        return sample_with_prob(logits, ids, sampling, positions)

    def _absorb(self, streams: mx.array, tokens: list[int], mtp_cache: MTPCache) -> tuple[mx.array, mx.array]:
        if mtp_cache.drafted:
            mtp_cache.trim(mtp_cache.drafted, self.args.indexer_compress_ratio)
            mtp_cache.drafted = 0
        mixed, out = self._mtp_step(tokens, streams, mtp_cache, last_only=True)
        return mixed[:, -1:], out[-1:]

    def draft(self, cache: list[Any], streams: mx.array, tokens: list[int], position: int, sampling: Any,
              count: int | None = None) -> list[int]:
        """Absorb the given residual streams and next tokens, then chain ``count`` drafts starting at ``position``."""

        mtp_cache = cache[-1]
        mixed, out = self._absorb(streams, [int(t) for t in tokens], mtp_cache)
        drafts: list[int] = []
        count = self.drafts if count is None else int(count)
        for j in range(count):
            d = int(self._draft_draw(mixed, sampling, [position + j]).item())
            drafts.append(d)
            if j + 1 < count:
                mixed, out = self._mtp_step([d], out, mtp_cache)
                mtp_cache.drafted += 1
        return drafts

    def speculate(self, cache: list[Any], tokens: mx.array, position: int, sampling: Any, start: int = 0,
                  last_only: bool = False, with_prob: bool = False, rows: list[int] | None = None) -> Any:
        """Absorb rows and draw lazy first drafts at position + 2 + i before the read; settle keeps the kept prefix."""

        mtp_cache = cache[-1]
        self._prepared.pop(id(mtp_cache), None)
        if mtp_cache.drafted:
            mtp_cache.trim(mtp_cache.drafted, self.args.indexer_compress_ratio)
            mtp_cache.drafted = 0
        tokens = tokens.reshape(-1)
        n_rows = int(tokens.shape[0])
        if rows is not None:
            streams = mx.take(self._streams, mx.array([int(r) for r in rows], dtype=mx.int32), axis=0)
        else:
            total = int(self._streams.shape[0])
            start = start + total if start < 0 else start
            streams = self._streams[start:start + n_rows]
        mixed, out = self._mtp_step(tokens, streams, mtp_cache)
        self._specs[id(mtp_cache)] = (out, n_rows)
        draw_fn = self._draft_draw_with_prob if with_prob else self._draft_draw
        if last_only:                      # the last row's draft only (every row still enters the head's cache)
            return draw_fn(mixed[:, -1:], sampling, [position + 1 + n_rows])
        return draw_fn(mixed, sampling, [position + 2 + r for r in range(n_rows)])

    def prepare_settle(self, cache: list[Any], firsts: mx.array, position: int, sampling: Any) -> None:
        """Before the read, build (not queue) the first chained step for keeping every row and all but one."""

        mtp_cache = cache[-1]
        spec = self._specs.get(id(mtp_cache))
        use_conf = self._depth_mode in ("conf_gate", "conf_cum")
        if spec is None or (not self.queued_chains and not use_conf):
            return
        out, rows = spec
        import os as _os
        default_min = 2 if (use_conf or self._depth_mode in ("p0_step", "p0_ema", "r16_adaptive")) else 3
        min_rows = int(_os.environ.get("TF_MTP_PREPARE_MIN", str(default_min)))
        if rows < min_rows:
            return
        before, built = dict(vars(mtp_cache)), {}
        fused = self.mtp_fused
        every, fused.eval_every = fused.eval_every, 0      # built, not queued: settle's async_eval queues the one used
        try:
            keeps = tuple(dict.fromkeys((rows, rows - 1, 1))) if use_conf else (rows, rows - 1)
            for keep in keeps:
                if keep < 1:
                    continue
                try:
                    if keep < rows:
                        mtp_cache.trim(rows - keep, self.args.indexer_compress_ratio)
                    mtp_cache.chaining = True    # as settle's steps: rows beside the buffers, nothing written in place
                    head = firsts[keep - 1:keep].astype(mx.uint32)
                    mixed, streams = self._mtp_step(head, out[keep - 1:keep], mtp_cache)
                    if use_conf:
                        draw = self._draft_draw_with_prob(mixed, sampling, [position + keep + 2])
                    else:
                        draw = self._draft_draw(mixed, sampling, [position + keep + 2])
                    mtp_cache.chaining = False
                    built[keep] = (position + keep + 1, streams, draw, dict(vars(mtp_cache)))
                finally:                        # the head's cache as speculate left it
                    mtp_cache.__dict__.clear()
                    mtp_cache.__dict__.update(before)
        finally:
            fused.eval_every = every
        self._prepared[id(mtp_cache)] = built

    def settle(self, cache: list[Any], keep: int, first: Any, position: int, sampling: Any, count: int,
               *, first_prob: float | None = None) -> Any:
        """Trim speculative MTP entries past ``keep``; return ``first``, then chained drafts from ``position``."""

        mtp_cache = cache[-1]
        out, rows = self._specs.pop(id(mtp_cache))
        use_conf = self._depth_mode in ("conf_gate", "conf_cum")
        built = self._prepared.pop(id(mtp_cache), {}).get(keep)
        if built is not None and (built[0] != position or count < 2 or (not self.queued_chains and not use_conf)):
            built = None
        if rows > keep and built is None:
            mtp_cache.trim(rows - keep, self.args.indexer_compress_ratio)
        if count <= 0:
            return []
        streams = out[keep - 1:keep]

        # Confidence-gated early exit (per-step or cumulative survival probability)
        if use_conf:
            first_id = int(first.item() if isinstance(first, mx.array) else first)
            drafts = [first_id]
            p0 = 1.0 if first_prob is None else float(first_prob)
            if count == 1 or p0 < self._conf_p0:
                return drafts
            cum_p = p0
            mtp_cache.chaining = True
            try:
                j = 1
                while j < count:
                    if j == 1 and built is not None:
                        _, streams, (tok_arr, prob_arr), after = built
                        mtp_cache.__dict__.clear()
                        mtp_cache.__dict__.update(after)
                        mtp_cache.chaining = True
                    else:
                        mixed, streams = self._mtp_step([drafts[-1]], streams, mtp_cache)
                        tok_arr, prob_arr = self._draft_draw_with_prob(mixed, sampling, [position + j])
                    mtp_cache.drafted += 1
                    pair = mx.concatenate([tok_arr, prob_arr]).tolist()
                    tok_j = int(pair[0])
                    p_j = float(pair[1]) * 1e-6
                    cum_p *= p_j

                    if self._depth_mode == "conf_gate":
                        if p_j < self._conf_tau:
                            if self._conf_keep_low and cum_p >= self._conf_keep:
                                drafts.append(tok_j)
                            break
                        drafts.append(tok_j)
                    else:
                        if cum_p < self._conf_keep:
                            break
                        drafts.append(tok_j)
                        if cum_p < self._conf_tau:
                            break
                    j += 1
            finally:
                mtp_cache.chaining = False
            return drafts

        if not self.queued_chains:
            drafts = [int(first.item() if isinstance(first, mx.array) else first)]
            for j in range(1, count):
                mixed, streams = self._mtp_step([drafts[-1]], streams, mtp_cache)
                mtp_cache.drafted += 1
                drafts.append(int(self._draft_draw(mixed, sampling, [position + j]).item()))
            return drafts
        # Keep ``first`` and chained draws on the GPU until the next round builds its inputs.
        head = (first.reshape(1).astype(mx.uint32) if isinstance(first, mx.array)
                else mx.array([int(first)], dtype=mx.uint32))
        if count == 1:
            return head if isinstance(first, mx.array) else [int(first)]
        chain = [head]
        mtp_cache.chaining = True              # the steps' rows go beside the buffers the last step still reads
        import os as _os
        batch_chain = _os.environ.get("TF_MTP_BATCH_CHAIN", "1") != "0"
        try:
            for j in range(1, count):
                if j == 1 and built is not None:   # built before the read: its head cache state, then queue it
                    _, streams, draw, after = built
                    mtp_cache.__dict__.clear()
                    mtp_cache.__dict__.update(after)
                    mtp_cache.chaining = True
                    chain.append(draw[0] if isinstance(draw, tuple) else draw)
                else:
                    mixed, streams = self._mtp_step(chain[-1], streams, mtp_cache)
                    chain.append(self._draft_draw(mixed, sampling, [position + j]))
                mtp_cache.drafted += 1
                if not batch_chain or j == 1:
                    mx.async_eval(chain[-1])   # kick step 1 immediately; batch j>=2 into final command buffer
        finally:
            mtp_cache.chaining = False
        drafts = mx.concatenate(chain)
        mx.async_eval(drafts)
        return drafts

    def settle_prefix(self, cache: list[Any], keep: int, first: int, position: int, sampling: Any,
                      count: int) -> tuple[Any, mx.array | None]:
        """Like ``settle`` for ``count >= 2``, also returning final MTP ``streams`` for optional continuation."""

        mtp_cache = cache[-1]
        out, rows = self._specs.pop(id(mtp_cache))
        built = self._prepared.pop(id(mtp_cache), {}).get(keep)
        if built is not None and (built[0] != position or count < 2 or not self.queued_chains):
            built = None
        if rows > keep and built is None:
            mtp_cache.trim(rows - keep, self.args.indexer_compress_ratio)
        if count <= 0:
            return [], None
        streams = out[keep - 1:keep]
        head = (first.reshape(1).astype(mx.uint32) if isinstance(first, mx.array)
                else mx.array([int(first)], dtype=mx.uint32))
        if count == 1:
            return (head if isinstance(first, mx.array) else [int(first)]), streams
        chain = [head]
        mtp_cache.chaining = True
        import os as _os
        batch_chain = _os.environ.get("TF_MTP_BATCH_CHAIN", "1") != "0"
        try:
            for j in range(1, count):
                if j == 1 and built is not None:
                    _, streams, draw, after = built
                    mtp_cache.__dict__.clear()
                    mtp_cache.__dict__.update(after)
                    mtp_cache.chaining = True
                    chain.append(draw[0] if isinstance(draw, tuple) else draw)
                else:
                    mixed, streams = self._mtp_step(chain[-1], streams, mtp_cache)
                    chain.append(self._draft_draw(mixed, sampling, [position + j]))
                mtp_cache.drafted += 1
                if not batch_chain or j == 1:
                    mx.async_eval(chain[-1])
        finally:
            mtp_cache.chaining = False
        drafts = mx.concatenate(chain)
        mx.async_eval(drafts)
        return drafts, streams

    def continue_settle(self, cache: list[Any], prev_drafts: list[int], streams: mx.array,
                        position: int, sampling: Any, extra: int) -> Any:
        """Continue chaining ``extra`` additional MTP steps after ``settle_prefix`` without losing cache sync."""

        if extra <= 0:
            return prev_drafts
        mtp_cache = cache[-1]
        chain = [mx.array([int(t)], dtype=mx.uint32) for t in prev_drafts]
        start_j = len(prev_drafts)
        mtp_cache.chaining = True
        import os as _os
        batch_chain = _os.environ.get("TF_MTP_BATCH_CHAIN", "1") != "0"
        try:
            for j in range(start_j, start_j + extra):
                mixed, streams = self._mtp_step(chain[-1], streams, mtp_cache)
                chain.append(self._draft_draw(mixed, sampling, [position + j]))
                mtp_cache.drafted += 1
                if not batch_chain:
                    mx.async_eval(chain[-1])
        finally:
            mtp_cache.chaining = False
        drafts = mx.concatenate(chain)
        mx.async_eval(drafts)
        return drafts

    def unspeculate(self, cache: list[Any]) -> None:
        """Undo ``speculate`` entirely (the round's rows are absorbed another way)."""

        self._prepared.pop(id(cache[-1]), None)
        spec = self._specs.pop(id(cache[-1]), None)
        if spec is not None:
            cache[-1].trim(spec[1], self.args.indexer_compress_ratio)

    # Shared rounds preserve each stream's serial bits and obey per-stream and total row limits.


def _last_row_attn(attn: Any, x: mx.array, cache: Any) -> mx.array:
    """Populate ``cache`` with all rows' k/v/index_keys, but compute q/gate/attention/o_proj ONLY for the last row!"""

    from tensorfold.kernels.qwen.flash_next.v1 import prefill_mm

    batch, length, _ = x.shape
    if length <= 1:
        return attn(x, cache)
    past = cache.offset
    linear = prefill_mm.linear
    keys = attn.k_norm(linear(attn.k_proj, x).reshape(batch, length, attn.kv_heads, attn.dims)).transpose(0, 2, 1, 3)
    values = linear(attn.v_proj, x).reshape(batch, length, attn.kv_heads, attn.dims).transpose(0, 2, 1, 3)
    keys = mx.fast.rope(keys, attn.rotary_dim, traditional=False, base=attn.base, scale=1.0, offset=past)
    index_query_all, index_key = attn.indexer.project(x)
    keys, values, raw = cache.update(keys, values, index_key)
    x_last = x[:, -1:]
    q = attn.q_proj(x_last).reshape(batch, 1, attn.heads, 2 * attn.dims)
    queries, gate = q[..., :attn.dims], q[..., attn.dims:].reshape(batch, 1, attn.heads * attn.dims)
    queries = attn.q_norm(queries).transpose(0, 2, 1, 3)
    queries = mx.fast.rope(queries, attn.rotary_dim, traditional=False, base=attn.base, scale=1.0, offset=past + length - 1)
    mask = attn.indexer.select(index_query_all[:, -1:], raw, cache, past + length - 1)
    out = mx.fast.scaled_dot_product_attention(queries, keys, values, scale=attn.scale, mask=mask)
    out = out.transpose(0, 2, 1, 3).reshape(batch, 1, -1)
    return attn.o_proj(out * mx.sigmoid(gate))


def last_row_layer(layer: Any, x: mx.array, cache: Any) -> mx.array:
    """``layer`` on rows ``x`` [1, R, W]: every row enters its attention cache, only the last row is carried on."""

    mixed, inject = layer.attn_hyper_connection(x)
    h = _write_back(x[:, -1:], _last_row_attn(layer.self_attn, mixed, cache), inject[:, -1:])
    mixed, inject = layer.mlp_hyper_connection(h)
    return _write_back(h, layer.mlp(mixed), inject)
