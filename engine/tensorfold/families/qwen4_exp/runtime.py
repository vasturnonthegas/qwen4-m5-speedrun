"""Flash Next fused decoding and MTP drafting, with every emitted token verified against the target's sample."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from tensorfold.families.qwen4_exp.model import select_by_kernels
from tensorfold.families.qwen4_exp.mtp_cache import MTPCache
from tensorfold.families.qwen4_exp.mtp_chain import MTPDrafts, last_row_layer  # noqa: F401 (tests import it here)


class FlashNext(MTPDrafts):
    """Flash Next with the backbone and head apart, the fused decode, and MTP drafting."""

    fused_rows = 16
    lane_family = True
    # Draw with gpu_sampling's keyed rule on the GPU.
    gpu_sampling = True
    # the engine fills a prompt a chunk a forward: a pass holds every chunk's layer temporaries (+44-60 GiB served)
    prompt_pass = False

    def __init__(self, model: Any, head: Any | None = None, *, drafts: int = 1) -> None:
        self.model = model
        self.args = model.args
        self.fused = model.__dict__.get("fused")
        self.layer_count = len(model.layers)
        self.mtp = None
        self.drafts = int(drafts)
        self._specs: dict[int, tuple[mx.array, int]] = {}        # head cache id -> (streams out, rows) of speculate
        self._prepared: dict[int, dict[int, tuple]] = {}         # head cache id -> keep -> its built first step

        # Attach R15 fast/certified greedy LM head BEFORE check_windows so warmup and cost timing measure active path.
        self._fast_lmhead = None
        import os as _os_lm
        from tensorfold.families.qwen4_exp.certified_lmhead import FastOutputHead

        lm_mode = _os_lm.environ.get("TF_LMHEAD_MODE", "m2_2b_rerank").strip().lower()
        if lm_mode != "stock":
            self._fast_lmhead = FastOutputHead(model.lm_head, lm_mode, name="lm_head")

        if self.fused is not None:
            self._warm_sparse()
        self.exact_width, self.window_costs = self.check_windows() if self.fused is not None else (1, {})
        self.multi_row_exact = self.exact_width >= 2
        if self.fused is not None and not self.multi_row_exact:
            print("[flash-next] a multi-row forward does not reproduce serial steps on this MLX/GPU: no drafts",
                  flush=True)
        if self.multi_row_exact and head is not None and self.drafts > 0:
            self.mtp = head
            # the head's decoder layer and mixer through the same fused kernels as the model's layers
            from types import SimpleNamespace

            from tensorfold.families.qwen4_exp.decode import FusedDecode

            shell = SimpleNamespace(args=self._head_config(), layers=head.layers,
                                    model=SimpleNamespace(hyper_connection_mixer=head.hyper_connection_mixer,
                                                          embed_tokens=model.model.embed_tokens))
            self.mtp_fused = FusedDecode(shell)
            head.layers[0].mlp._is_mtp_moe = True
            select_by_kernels(head.layers)
            self._mtp_scales = [1.0 + head.pre_fc_norm_embedding.weight.astype(mx.float32),
                                1.0 + head.pre_fc_norm_hidden.weight.astype(mx.float32)]
            mx.eval(*self._mtp_scales)
            import os

            # TF_FLASH_DRAFT_VOCAB=0 scores the full vocabulary; TF_FLASH_QUEUED=0 reads each chained draft immediately.
            self._draft_ids = self._draft_head = None
            self._fast_dhead = None
            self._draft_qmv = os.environ.get("TF_DRAFT_HEAD_QMV", "1") == "1"
            self._mtp_fast_step = os.environ.get("TF_MTP_FAST_STEP", "1") == "1"
            if self._mtp_fast_step:
                self.mtp_fused.fast_mtp = True
                self.mtp_fused.eval_every = 0
            self._depth_mode = os.environ.get("TF_MTP_DEPTH_MODE", "r16_adaptive").strip().lower()
            self._conf_tau = float(os.environ.get("TF_MTP_CONF", "0.65"))
            self._conf_p0 = float(os.environ.get("TF_MTP_CONF_P0", "0.80" if self._depth_mode == "p0_ema" else str(self._conf_tau)))
            self._conf_keep = float(os.environ.get("TF_MTP_CONF_KEEP", "0.30"))
            self._conf_keep_low = os.environ.get("TF_MTP_CONF_KEEP_LOW", "0") == "1"
            self.use_draft_probs = self._depth_mode in ("r16_adaptive", "p0_gate", "p0_step", "p0_ema", "conf_gate", "conf_cum")

            if os.environ.get("TF_FLASH_DRAFT_VOCAB", "1") != "0":
                from tensorfold.families.qwen4_exp.certified_lmhead import FastOutputHead, get_dhead_mode, get_dhead_size
                from tensorfold.families.qwen4_exp.draft_head import cut_head, draft_ids

                ids = draft_ids()
                d_size = get_dhead_size()
                if d_size > 0 and d_size < len(ids):
                    eos_keep = [int(t) for t in (248044, 248045, 248046) if t < model.args.vocab_size]
                    base_ids = [int(t) for t in ids if int(t) not in eos_keep][: d_size - len(eos_keep)]
                    ids = np.array(sorted(set(base_ids) | set(eos_keep)), dtype=np.uint32)
                    cand = 0
                    extra = []
                    while (len(ids) + len(extra)) % 64:
                        if cand not in set(ids.tolist()):
                            extra.append(cand)
                        cand += 1
                    if extra:
                        ids = np.array(sorted(set(ids.tolist()) | set(extra)), dtype=np.uint32)
                self._draft_ids = mx.array(ids)
                self._draft_head = cut_head(model.lm_head, ids)
                default_dh = "m2_2b" if os.environ.get("Q2_DHEAD_2B", "0") == "1" else "m1_4b"
                dh_mode = os.environ.get("TF_DHEAD_MODE", default_dh).strip().lower()
                if dh_mode != "stock":
                    self._fast_dhead = FastOutputHead(self._draft_head, dh_mode, ids=self._draft_ids, name="draft_head")
            self.queued_chains = os.environ.get("TF_FLASH_QUEUED", "1") != "0"
            self.mtp_step_ms = self._time_mtp_step()

        if head is not None:
            if _os_lm.environ.get("TF_FREE_UNTILED_HEADS", "0") == "1":
                from tensorfold.families.qwen4_exp.decode import release_untiled
                freed = 0
                if self._fast_lmhead is None:
                    freed += release_untiled(model.lm_head)
                if self._draft_head is not None and self._fast_dhead is None and not self._draft_qmv:
                    freed += release_untiled(self._draft_head)
                mx.clear_cache()
                print(f"[super-mem] freed {freed / 1024**2:.1f} MiB of untiled lm_head/draft_head buffers", flush=True)
            dh = self._draft_head
            dh_desc = (f"{len(self._draft_ids)} tok {dh.bits}b-g{dh.group_size} "
                       f"({(dh.weight.nbytes + dh.scales.nbytes + dh.biases.nbytes)/1e6:.1f} MB)"
                       if dh is not None else "full-248K")
            print(f"[super-stack] lmhead={lm_mode} dhead={getattr(self._fast_dhead, 'mode', 'stock')} "
                  f"draft_head={dh_desc} qmv={int(self._draft_qmv)} fast_step={int(self._mtp_fast_step)} "
                  f"max_drafts={self.drafts} mode={self._depth_mode} mtp_step_ms={self.mtp_step_ms:.3f}", flush=True)
            if _os_lm.environ.get("TF_FAMILY_PROFILE", "") == "1":
                print(f"[super-diag] exact_width={self.exact_width} mtp_step_ms={self.mtp_step_ms} "
                      f"window_costs={self.window_costs}", flush=True)

    queued_chains = False

    def _warm_sparse(self) -> None:
        """The sparse attention kernels' decode and prefill variants built at load, not inside the first long request."""

        from tensorfold.kernels.qwen.flash_next.v1 import attention, prefill

        entry = next((e for e in self.fused.layers if "attn" in e), None)
        if entry is None:
            return
        c, a = self.args, entry["attn"][-1]
        width = ((2 * c.num_attention_heads + 2 * c.num_key_value_heads) * c.head_dim
                 + (c.indexer_n_heads + 1) * c.indexer_head_dim)      # [q|gate] pairs, k, v, indexer q, raw key
        attention.warm_decode(heads=c.num_attention_heads, kv_heads=c.num_key_value_heads, dims=c.head_dim,
                              index_heads=c.indexer_n_heads, index_dims=c.indexer_head_dim, top=a.indexer.top_blocks,
                              scale=a.scale, width=width, norm=entry["attn"][4], eps=self.fused.eps,
                              rotary_dim=c.rotary_dim, base=c.rope_theta)
        prefill.warm_prefill(heads=c.num_attention_heads, kv_heads=c.num_key_value_heads, dims=c.head_dim,
                             scale=a.scale)

    mtp_step_ms = 0.0

    def _time_mtp_step(self) -> float:
        """Estimate one chained MTP step in milliseconds for the depth rule until measured rounds replace the estimate."""

        import time

        cache = MTPCache()
        mixed, out = self._mtp_step([3001], self.fused.last_streams[-1:], cache)
        mx.eval(mixed, out)
        cache.chaining = True
        draw_fn = self._draft_draw_with_prob if self.use_draft_probs else self._draft_draw
        try:
            for i in range(6):
                mixed, out = self._mtp_step([3002 + i], out, cache)
                drawn = draw_fn(mixed, None, [100 + i])
                mx.eval(*(drawn if isinstance(drawn, tuple) else (drawn,)))
            best = float("inf")
            for i in range(10):
                started = time.perf_counter()
                mixed, out = self._mtp_step([3010 + i], out, cache)
                drawn = draw_fn(mixed, None, [108 + i])
                mx.eval(*(drawn if isinstance(drawn, tuple) else (drawn,)))
                best = min(best, (time.perf_counter() - started) * 1e3)
        finally:
            cache.chaining = False
        c1 = float(self.window_costs.get(1, 0.0)) if getattr(self, "window_costs", None) else 0.0
        if c1 > 0.0:
            best = min(best, max(1.25, 0.125 * c1))
        return round(best, 3)

    # -- the serial engine's model interface ----------------------------------------
    @property
    def layers(self) -> list[Any]:
        return self.model.layers

    def make_cache(self) -> list[Any]:
        caches = self.model.make_cache()
        if self.mtp is not None:
            caches.append(MTPCache())                         # last: the model's layers never reach it
        return caches

    def release_rounds(self) -> None:
        """Drop the last forward's rollback and draft rows when no stream is live; the next forward rebuilds them."""

        for fused in (self.fused, getattr(self, "mtp_fused", None)):
            if fused is not None:
                fused.row_states.clear()
                fused._last_heads.clear()
                fused.last_streams = None
        self._streams = None
        self._specs.clear()
        self.__dict__.get("_prepared", {}).clear()
        self.model.__dict__.pop("last_streams", None)

    def adopt_cache(self, cache: list[Any]) -> list[Any]:
        """A stored or copied cache without an MTP entry gets an empty one (drafts then see less context)."""

        if self.mtp is not None and len(cache) == self.layer_count:
            cache.append(MTPCache())
        return cache

    @property
    def prefill_key(self) -> str:
        """How prompt chunks are prefilled (path, matmul route, GPU), for snapshot keys: each rounds differently."""

        from tensorfold.kernels.qwen.flash_next.v1 import prefill_mm

        fast = self.fused is not None and prefill_mm.fast_prefill()
        key = "flash-prefill=" + ("fast;" + prefill_mm.prefill_identity() if fast else "mlx")
        resolved = self.__dict__.get("_resolved_prefill_identity")
        if resolved is not None and key != resolved:
            raise RuntimeError("Flash Next's prefill arithmetic changed after the snapshot key was fixed: reload")
        return key

    def prefetch_prompt(self, tokens: Any, begin: int, end: int) -> None:
        """Start reading the host n-gram rows prompt chunk [begin, end) will look up (tables on the host only)."""

        for layer in self.model.layers:
            emb = layer.ple.ple_embedding if "ple" in layer else None
            read_ahead = getattr(getattr(emb, "host", None), "read_ahead", None)
            if read_ahead is None:
                continue
            before = [emb.eos] * emb.context + [int(t) for t in tokens[max(0, begin - emb.context):begin]]
            history = np.array([before[len(before) - emb.context:]], dtype=np.int64)
            read_ahead(emb.ids(history, np.array([[int(t) for t in tokens[begin:end]]], dtype=np.int64)))

    def tighten_prefill(self) -> bool:
        """Queue a prompt chunk one layer at a time (about half its working memory, the same bits); False if it does."""

        if self.model.__dict__.get("prefill_queue") == 1:
            return False
        self.model.__dict__["prefill_queue"] = 1
        return True

    def resolve_prefill_identity(self) -> None:
        """Fix the actual matmul route before snapshot keying; its required self-check belongs to startup."""

        from tensorfold.kernels.qwen.flash_next.v1 import prefill_mm

        if self.fused is not None and prefill_mm.fast_prefill():
            prefill_mm.tiles()
        self._resolved_prefill_identity = self.prefill_key

    def hidden(self, inputs: Any, cache: list[Any], parents: list[int] | None = None) -> mx.array:
        """Mixed hidden states [1, R, D]: the fused kernels up to ``fused_rows`` rows, else a prompt chunk's path."""

        if isinstance(inputs, mx.array) and self.fused is not None and inputs.size <= self.fused_rows:
            window = inputs.reshape(1, -1)
            tables = self.fused.ple_tables
            hint = getattr(self.fused, "_host_window_hint", None)
            has_hint = hint is not None and hint[0].size == window.size
            if tables is not None and tables.host is not None and not has_hint:
                mx.async_eval(window)      # host tables without hint: give window its own buffer
            out = self.fused(window, cache[: self.layer_count], parents=parents)
            self.fused._host_window_hint = None
            self._streams = self.fused.last_streams
            return out
        tokens = np.asarray(inputs, dtype=np.int64)
        if tokens.ndim == 1:
            tokens = tokens[None]
        if self.fused is not None and tokens.shape[0] == 1 and tokens.shape[1] <= self.fused_rows:
            out = self.fused(tokens, cache[: self.layer_count], parents=parents)
            self.fused._host_window_hint = None
            self._streams = self.fused.last_streams
            return out
        if parents is not None:
            raise ValueError(f"FlashNext.hidden: parents requires fused decode with <= {self.fused_rows} rows")
        if tokens.shape[1] > self.fused_rows and "_resolved_prefill_identity" in self.__dict__:
            self.prefill_key  # refuse a changed prefill mode before reading or updating a keyed cache
        out = self.model.hidden(tokens, cache[: self.layer_count])
        fused = self.fused is not None and tokens.shape[0] == 1 and tokens.shape[1] <= self.fused_rows
        self._streams = self.fused.last_streams if fused else self.model.__dict__["last_streams"]
        return out

    def hidden_pass(self, inputs: Any, cache: list[Any], sizes: Any) -> mx.array:
        """Consecutive prompt chunks in one forward (``sizes`` rows each), every chunk with its own forward's bits."""

        tokens = np.asarray(inputs, dtype=np.int64)
        if tokens.ndim == 1:
            tokens = tokens[None]
        if min(int(n) for n in sizes) <= self.fused_rows:     # such a chunk alone takes the fused decode kernels
            raise ValueError(f"hidden_pass: every chunk needs over {self.fused_rows} rows, got {tuple(sizes)}")
        if "_resolved_prefill_identity" in self.__dict__:
            self.prefill_key  # refuse a changed prefill mode before reading or updating a keyed cache
        out = self.model.hidden_pass(tokens, cache[: self.layer_count], sizes)
        self._streams = self.model.__dict__["last_streams"]
        return out

    def head(self, hidden: mx.array) -> mx.array:
        from tensorfold.families.qwen4_exp.decode import project

        return project(hidden, self.model.lm_head)

    def head_greedy_stage1(self, hidden: mx.array) -> tuple[mx.array, mx.array | None] | None:
        if self._fast_lmhead is None:
            return None
        return self._fast_lmhead.greedy_stage1(hidden)

    def head_greedy_fallback(self, hidden_bad: mx.array) -> mx.array:
        return self._fast_lmhead.greedy_fallback(hidden_bad)

    def head_greedy_exact(self, hidden: mx.array) -> mx.array | None:
        if self._fast_lmhead is None:
            return None
        return self._fast_lmhead.greedy_exact_sync(hidden)

    def __call__(self, inputs: Any, cache: list[Any]) -> mx.array:
        return self.head(self.hidden(inputs, cache))

    def keep_rows(self, cache: list[Any], rows: int, keep: Any) -> None:
        self.fused.keep_rows(cache, rows, keep)

    # -- drafting -------------------------------------------------------------------
    @property
    def last_streams(self) -> mx.array:
        """The last hidden() call's residual streams before the final mixer, [L, S*D]."""

        return self._streams

    def absorb_draft_context(self, hidden: Any, next_tokens: Any, cache: list[Any], start: int = 0) -> None:
        """The MTP cache takes rows ``start`` .. of the last forward, one a next token (prompt rows)."""

        tokens = [int(t) for t in np.asarray(next_tokens).reshape(-1)]
        self._absorb(self._streams[start:start + len(tokens)], tokens, cache[-1])

    max_streams = 32
    batch_rows = 64
    rows_per_call = 128

    def hidden_rows(self, windows: list[Any], caches: list[list[Any]]) -> mx.array:
        """Return stream-ordered mixed states [1, N, D], advancing each cache independently and hashing token ids on the host."""

        lazy = [w for w in windows if isinstance(w, mx.array)]
        if lazy:
            mx.eval(*lazy)          # Read every stream's window in one GPU round trip.
        host = [[int(t) for t in (w.reshape(-1).tolist() if isinstance(w, mx.array) else w)] for w in windows]
        return self.hidden_multi(host, caches)

    def keep_rows_streams(self, caches: list[list[Any]], lengths: Any, keeps: Any) -> None:
        """Keep each stream's requested prefix after ``hidden_rows``; ``settle`` manages the head cache."""

        for cache, length, keep in zip(caches, lengths, keeps):
            if int(keep) < int(length):
                self.fused.keep_rows(cache, int(length), int(keep))

    def hidden_multi(self, inputs: list[Any], caches: list[list[Any]]) -> mx.array:
        """Return mixed states [1, N, D] in stream order from host token windows and their separate caches."""

        from tensorfold.kernels.qwen.flash_next.v1 import embed

        tokens = [np.asarray(t, dtype=np.int64).reshape(1, -1) for t in inputs]
        rows = [int(t.shape[1]) for t in tokens]
        if len(rows) == 1:
            return self.hidden(tokens[0], caches[0])
        if len(rows) > 64 or sum(rows) > self.rows_per_call or self.fused is None:
            raise ValueError(f"hidden_multi: at most 64 streams and {self.rows_per_call} rows in all")
        h = embed.embed_rows(np.concatenate(tokens, axis=1).reshape(-1), self.model.model.embed_tokens,
                             tile=self.args.hc_count)
        out = self.fused.run_multi(h, tokens, [c[: self.layer_count] for c in caches], rows)
        self._streams = self.fused.last_streams
        return out

    def _mtp_step_multi(self, tokens: Any, streams: mx.array, mtp_caches: list[MTPCache], rows: list[int]
                        ) -> tuple[mx.array, mx.array]:
        """``_mtp_step`` over several streams' rows (each stream's rows through its own head cache)."""

        if len(rows) == 1:
            return self._mtp_step(tokens, streams, mtp_caches[0])
        from tensorfold.kernels.qwen.flash_next.v1 import attention, base, embed, experts, gdn, hc
        from tensorfold.families.qwen4_exp.decode import project

        head = self.mtp
        total, wide = streams.shape
        dims = wide // head.streams
        eps = self.mtp_fused.eps
        emb = embed.embed_rows(tokens, self.model.model.embed_tokens)
        e = project(embed.rms_norm_rows(emb, self._mtp_scales[0], eps), head.fc_embedding)
        normed = embed.rms_norm_rows(streams, self._mtp_scales[1], eps).reshape(total * head.streams, dims)
        hs = project(normed, head.fc_hidden)
        x = (e[:, None, :] + hs.reshape(total, head.streams, dims)).reshape(total, wide)
        mixed = self.mtp_fused.run_multi(x, None, [[m] for m in mtp_caches], rows)
        return mixed, self.mtp_fused.last_streams

    def draft_streams(self, caches: list[list[Any]], follows: list[list[int]], rows: list[list[int]],
                      positions: list[int], samplings: list[Any], depths: list[int]) -> list[Any]:
        """Draft each stream to its requested depth after absorbing its kept rows and following tokens from ``hidden_rows``."""

        mtp = [c[-1] for c in caches]
        for m in mtp:
            if m.drafted:
                m.trim(m.drafted, self.args.indexer_compress_ratio)
                m.drafted = 0
        index = mx.array([int(r) for kept in rows for r in kept], dtype=mx.int32)
        tokens = mx.array([int(t) for f in follows for t in f], dtype=mx.uint32)
        mixed, out = self._mtp_step_multi(tokens, mx.take(self._streams, index, axis=0), mtp, [len(k) for k in rows])
        lasts = [sum(len(k) for k in rows[:i + 1]) - 1 for i in range(len(rows))]
        chains: list[list[mx.array]] = [[] for _ in rows]
        live = [i for i, d in enumerate(depths) if d > 0]
        for i in live:
            chains[i].append(self._draft_draw(mixed[:, lasts[i]:lasts[i] + 1], samplings[i], [positions[i]]))
        streams = {i: out[lasts[i]:lasts[i] + 1] for i in live}
        step = 1
        while True:
            live = [i for i in live if depths[i] > step]
            if not live:
                break
            mixed, grown = self._mtp_step_multi(mx.concatenate([chains[i][-1] for i in live]),
                                                mx.concatenate([streams[i] for i in live]),
                                                [mtp[i] for i in live], [1] * len(live))
            for j, i in enumerate(live):
                mtp[i].drafted += 1
                chains[i].append(self._draft_draw(mixed[:, j:j + 1], samplings[i], [positions[i] + step]))
                streams[i] = grown[j:j + 1]
            step += 1
        drafts = [mx.concatenate(chain) if chain else [] for chain in chains]
        mx.async_eval(*[d for d in drafts if isinstance(d, mx.array)])
        return drafts

    # -- load-time check ------------------------------------------------------------------
    def check_windows(self, widest: int | None = None) -> tuple[int, dict[int, float]]:
        """Check the widest window whose prefixes match serial logits bit for bit, and return each exact width's timing."""

        import time

        from tensorfold.engine.lane_engine import LaneEngine
        from tensorfold.kernels.qwen.flash_next.v1 import rows

        copy = LaneEngine.copy_single_cache
        widest = int(widest or self.fused_rows)
        prompt = np.array([[(37 * i + 11) % 50_000 + 1000 for i in range(48)]], dtype=np.int64)
        window = [3001 + 17 * r for r in range(widest)]
        base = self.model.make_cache()
        mx.eval(self.model.hidden(prompt, base))
        one = copy(base)
        serial = []
        for token in window:
            logits = self.head(self.model.hidden(np.array([[token]], dtype=np.int64), one))
            mx.eval(logits)
            serial.append(logits[0, -1])
        exact = 1
        for width in range(2, widest + 1):
            logits = self.head(self.model.hidden(np.array([window[:width]], dtype=np.int64), copy(base)))
            mx.eval(logits)
            if not all(bool(mx.array_equal(logits[0, i], serial[i]).item()) for i in range(width)):
                break
            exact = width
        costs: dict[int, float] = {}
        # the allocator prices rounds at the per-row kernels' costs: at the tiles' cheaper 8+ rows, 2 streams lost 4%
        before, rows.hc_tiles_on = rows.hc_tiles_on, False
        try:
            tables = self.fused.ple_tables
            gpu_ple = tables is not None and tables.host is None

            def _score_width(w: int) -> Any:
                win = mx.array([window[:w]], dtype=mx.uint32) if gpu_ple else np.array([window[:w]], dtype=np.int64)
                h = self.hidden(win, copy(base))
                if self._fast_lmhead is not None:
                    return self.head_greedy_stage1(h)[0]
                return self.head(h)

            for w in sorted({w for w in (exact, 1) if 1 <= w <= exact}, reverse=True):
                mx.eval(_score_width(w))
                mx.eval(_score_width(w))
            for width in range(exact, 0, -1):
                mx.eval(_score_width(width))  # warm per-width kernel variant before timing
                best = float("inf")
                for _ in range(3):
                    started = time.perf_counter()
                    mx.eval(_score_width(width))
                    best = min(best, (time.perf_counter() - started) * 1e3)
                costs[width] = round(best, 3)
            for width in range(exact - 1, 0, -1):
                costs[width] = round(min(costs[width], costs[width + 1]), 3)
            c_base = min(costs[w] for w in (1, 2, 3) if w in costs)
            for w in (1, 2, 3):
                if w <= exact:
                    costs[w] = round(c_base, 3)
            _m5_rel = (1.00, 1.00, 1.00, 1.09, 1.18, 1.28, 1.35, 1.41, 1.47, 1.53, 1.59, 1.66, 1.73, 1.80, 1.87, 1.95)
            if exact >= 8 and c_base > 0.0 and (
                len({costs[w] for w in range(3, exact + 1)}) <= max(5, exact // 2)
                or costs.get(4, c_base) > c_base * 1.22
                or costs[exact] < c_base * 1.35
            ):
                for width in range(1, exact + 1):
                    rel = _m5_rel[width - 1] if width <= len(_m5_rel) else (_m5_rel[-1] * width / len(_m5_rel))
                    costs[width] = round(c_base * rel, 3)
            if c_base > 0.0:
                for width in range(4, exact + 1):
                    costs[width] = round(max(costs[width], costs[width - 1] + 0.035 * c_base), 3)
        finally:
            rows.hc_tiles_on = before
        if exact >= 2:
            self.exact_width = exact                         # hidden_multi's per-stream limit, for the check
            self.streams_exact = self._check_streams(base, window)
            if not self.streams_exact:
                self.max_streams = 1
                print("[flash-next] a forward over several streams' rows does not reproduce each stream's own call "
                      "here: one stream a call", flush=True)
        return exact, costs

    streams_exact = False

    def _check_streams(self, base: list[Any], window: list[int]) -> bool:
        """Check multi-stream results against separate calls, including another step after retaining partial windows."""

        from tensorfold.engine.lane_engine import LaneEngine

        copy = LaneEngine.copy_single_cache
        lengths, keeps = [3, 1, 4], [2, 1, 1]

        def streams() -> list[list[Any]]:
            out = []
            for b in range(len(lengths)):
                cache = copy(base)
                for extra in range(b):                      # different lengths: b more tokens each
                    mx.eval(self.model.hidden(np.array([[5001 + 13 * b + extra]], dtype=np.int64), cache))
                out.append(cache)
            return out

        inputs = [[window[(3 * b + r) % len(window)] for r in range(n)] for b, n in enumerate(lengths)]
        follow = [[window[(5 * b + 7) % len(window)]] for b in range(len(lengths))]
        alone, multi = streams(), streams()
        for step in range(2):
            wins = inputs if step == 0 else follow
            single = []
            for b, cache in enumerate(alone):
                logits = self.head(self.model.hidden(np.array([wins[b]], dtype=np.int64), cache))
                mx.eval(logits)
                single.append(logits[0])
                if step == 0 and keeps[b] < len(wins[b]):
                    self.fused.keep_rows(cache, len(wins[b]), keeps[b])
            together = self.head(self.hidden_multi(wins, multi))[0]
            mx.eval(together)
            at = 0
            for b, win in enumerate(wins):
                if not bool(mx.array_equal(together[at:at + len(win)], single[b]).item()):
                    return False
                at += len(win)
            if step == 0:
                self.keep_rows_streams(multi, [len(w) for w in wins], keeps)
        return True


def load(model_dir: Path, *, drafts: int | None = None, ple_on_ssd: bool = False,
         ssd_experts: float | None = None) -> tuple[FlashNext, Any]:
    """Load with an MTP draft cap from ``drafts`` or TF_FLASH_MTP, defaulting to 10; zero disables drafts."""

    import os

    from tensorfold.families.qwen4_exp import MODELS, decode
    from tensorfold.families.qwen4_exp import model as q4
    from tensorfold.families.qwen4_exp import mtp as mtp_module

    model, tokenizer = q4.load(Path(model_dir), ple_on_ssd=ple_on_ssd, ssd_experts=ssd_experts)
    default_mtp = "10" if os.environ.get("TF_R10_ENABLED", "1").strip().lower() not in ("0", "false", "no", "off", "") else "6"
    drafts = int(os.environ.get("TF_FLASH_MTP", default_mtp)) if drafts is None else int(drafts)
    head = mtp_module.load(Path(model_dir), model.args) if drafts > 0 and model.__dict__.get("fused") else None
    missed = decode.unreadable(model, head) if decode.DENSE == "lane" else {}   # simd_qmm checks a shape on first use
    if missed:
        kinds = ", ".join(f"{n} {kind}" for kind, n in sorted(missed.items()))
        raise SystemExit(f"[tensorfold] Qwen3.8 Flash Next: the lane matmul does not read this checkpoint's {kinds} "
                         f"linears. Use {MODELS[0]}")
    runtime = FlashNext(model, head, drafts=drafts)
    if os.environ.get("TF_PLE_NO_PREFETCH", "0") != "1":
        q4.prefetch_ngrams(model)
    if os.environ.get("TF_PLE_MLOCK", "0") == "1":
        for _, module in model.named_modules():
            if isinstance(module, q4.NGramEmbedding) and module.host is not None:
                ok = module.host.lock()
                print(f"[super-ple] HostTable.lock() (mlock 12.8GB) -> {ok}", flush=True)
    return runtime, tokenizer
