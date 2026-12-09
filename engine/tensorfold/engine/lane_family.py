"""Verify drafts against position-keyed target samples and roll back every cache to accepted rows so shared and serial rounds agree."""

from __future__ import annotations

import os
import time
from typing import Any, Sequence

from tensorfold.engine.family_common import _PROFILE, _ROUND_LOG, drop_spares
from tensorfold.engine.family_depth import DraftDepth, extend_costs
from tensorfold.engine.family_prefill import FamilyPrefill
from tensorfold.engine.family_shared import SharedRounds


class FamilyRounds(FamilyPrefill, SharedRounds, DraftDepth):
    """Provide lane-engine rounds for models exposing the ``lane_family`` protocol."""

    # Require enough matching context to reject coincidental copied continuations such as indentation.
    enter_match = 8

    def _family_setup(self) -> None:
        model = self.model
        self._live: list[tuple[Any, list[Any]]] = []
        self.paused: set[str] = set()                # held back from rounds for memory; their state untouched
        self._inflight: dict[str, Any] = {}          # stream id -> next token (GPU array), already queued
        self._next: dict[str, Any] = {}              # stream id -> the head's drafts for the next round
        self._mode: dict[str, str] = {}              # stream id -> "pipe" | "drain" | "verify" | "exit"
        self._depth_state: dict[str, dict[str, Any]] = {}
        self.drafted = 0
        self.accepted = 0
        self.pipelined = bool(getattr(model, "gpu_tokens", False))
        self.family_width = max(1, min(int(getattr(model, "exact_width", 1) or 1), int(self.max_rows)))
        self.max_copy = self.family_width - 1
        # a copy's first window; alone, one that lands whole doubles the next (rows) and one that breaks starts over
        self.first_copy = max(1, min(self.max_copy, int(getattr(model, "first_copy_rows", 0) or self.family_width) - 1))
        self._copy_width: dict[str, int] = {}        # stream id -> tokens its next copy may take while it runs alone
        self._alone = True                           # this step has one live stream: its copies may take their ramp
        self.base_width = min(self.family_width, self.first_copy + 1)   # forced windows and shared rounds keep it
        self.family_mtp = (getattr(model, "mtp", None) is not None and self.family_width >= 2
                           and callable(getattr(model, "speculate", None)))
        self.speculate_early = bool(getattr(model, "speculate_early", True))
        prior = getattr(model, "draft_prior", None)
        if prior:
            self.depth_prior = tuple(float(p) for p in prior)
        self.most_drafts = max(0, min(int(getattr(model, "drafts", 1) or 0), self.family_width - 1,
                                      int(self.max_draft)))
        costs = getattr(model, "window_costs", None) or {}
        self.family_costs = {int(w): float(ms) for w, ms in costs.items() if 1 <= int(w) <= self.family_width}
        self.mtp_step_ms = float(getattr(model, "mtp_step_ms", 0.0) or 0.0)
        _dmode = getattr(model, "_depth_mode", "stock")
        if _dmode in ("fast_ema", "p0_gate"):
            self.depth_rate = float(os.environ.get("TF_MTP_EMA_RATE", "0.25"))
            self._probe_every = int(os.environ.get("TF_MTP_PROBE_EVERY", "5"))
            self.depth_prior = (0.90, 0.84, 0.78, 0.72, 0.66, 0.60, 0.55, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50)
        elif _dmode in ("p0_ema", "r16_adaptive"):
            self.depth_rate = float(os.environ.get("TF_MTP_EMA_RATE", "0.25"))
            self.cost_rate = float(os.environ.get("TF_MTP_COST_RATE", "0.35"))
            self._probe_every = int(os.environ.get("TF_MTP_PROBE_EVERY", "6"))
            self._spec_overhead_ms = float(os.environ.get("TF_MTP_SPEC_MS", "1.0"))
            self._chain_step_ms = float(os.environ.get("TF_MTP_CHAIN_MS", "0.65" if _dmode == "r16_adaptive" else "1.5"))
            if _dmode == "r16_adaptive":
                self.depth_prior = (0.88, 0.81, 0.77, 0.76, 0.74, 0.71, 0.68, 0.65, 0.62, 0.60, 0.58, 0.55, 0.52, 0.50, 0.48)
            else:
                r1 = float(os.environ.get("TF_MTP_PRIOR_R1", "0.55"))
                r2 = float(os.environ.get("TF_MTP_PRIOR_R2", "0.20"))
                self.depth_prior = (0.85, r1, r2, 0.05, 0.02, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01)
        _custom_prior = os.environ.get("TF_MTP_PRIOR", "").strip()
        self._custom_prior_set = False
        if _custom_prior:
            vals = [float(v) for v in _custom_prior.split(",") if v.strip()]
            if vals:
                while len(vals) < 15:
                    vals.append(vals[-1])
                self.depth_prior = tuple(vals[:15])
                self._custom_prior_set = True
        self._round_ms: dict[int, float] = {}        # measured wall time of a round with d head drafts
        # several live streams share one forward (``model.hidden_rows``) of at most this many rows and streams
        self.family_streams = (self.family_width >= 2 and getattr(model, "streams_exact", True) is True
                               and callable(getattr(model, "hidden_rows", None)))
        self.batch_rows = int(getattr(model, "batch_rows", 0) or 32)
        self.batch_streams = int(getattr(model, "max_streams", 0) or 32) if self.family_streams else 1
        self._served: dict[str, int] = {}            # stream id -> the last shared round it took part in
        self._shared_rounds = 0
        # Allocation uses forward cost by total rows and round overhead by stream count.
        timed = {int(w): float(ms) for table in (costs, getattr(model, "shared_costs", None) or {})
                 for w, ms in table.items() if 1 <= int(w) <= self.batch_rows}
        self.shared_costs = extend_costs(timed, self.batch_rows)
        if timed and self.family_streams and max(timed) < self.batch_rows:
            print(f"[lanes] forward costs timed up to {max(timed)} rows of a shared round's {self.batch_rows}: wider "
                  f"rounds are costed at {timed[max(timed)] / max(timed):.2f} ms a row", flush=True)
        self._overhead_ms: dict[int, float] = {}
        # heads that give each drafted node's chance of landing draft a budget first; rows are allocated after
        self.node_probabilities = callable(getattr(model, "draft_probabilities", None))
        self._granted: dict[str, int] = {}           # stream id -> drafts its last shared round kept
        self._grammar_window: dict[str, Any] = {}    # stream id -> the window its grammar kept, masked at the draw
        self._r10_enabled = os.environ.get("TF_R10_ENABLED", "1").strip().lower() not in ("0", "false", "no", "off", "")
        self._r10_cal_prior = os.environ.get("TF_R10_CAL_PRIOR", "1").strip().lower() not in ("0", "false", "no", "off", "")
        self._r10_skip_prepare = os.environ.get("TF_R10_SKIP_PREPARE", "1").strip().lower() not in ("0", "false", "no", "off", "")
        try:
            self._r10_probe_every = int(os.environ.get("TF_R10_PROBE_EVERY", "12"))
        except ValueError:
            self._r10_probe_every = 12
        self._r10_telemetry = os.environ.get("TF_R10_TELEMETRY", "0").strip() == "1"
        self._r10_spec_overhead_ms = 1.5
        self._hybrid_meta: dict[str, dict[str, Any]] = {}

    def _hybrid_proposer(self, stream: Any) -> Any:
        """Return stream's HybridNGramProposer when R10 hybrid drafting is active (unwrapping ToolCallProposer)."""
        if not self._r10_enabled:
            return None
        prop = stream.proposer
        if prop is None:
            return None
        if hasattr(prop, "structure"):
            prop = getattr(prop, "fallback", None)
        if prop is not None and hasattr(prop, "plan_anchor1") and getattr(prop, "enabled", True):
            return prop
        return None

    @staticmethod
    def _tool_proposer(stream: Any) -> Any:
        prop = getattr(stream, "proposer", None)
        return prop if (prop is not None and hasattr(prop, "plan_with_m1")) else None

    def _draw(self, logits: Any, sampling: Any, positions: Any) -> Any:
        """Use the same model sampler or GPU sampler for every draw so streams match their own serial runs."""

        import mlx.core as mx

        from tensorfold.engine.gpu_sampling import sample as gpu_sample

        own = getattr(self.model, "sample", None)
        if callable(own):
            out = own(logits, sampling, positions)
            return out if isinstance(out, mx.array) else mx.array([int(t) for t in out], dtype=mx.uint32)
        return gpu_sample(logits, sampling, positions)

    def _family_step(self) -> dict[str, list[int]]:
        landed: dict[str, list[int]] = {}
        for stream_id, queued in list(self._next.items()):
            if callable(queued):                  # a new stream's first drafts, settled before anything reads them
                self._next[stream_id] = queued()
        live = [(s, c) for s, c in self._live if not s.finished and s.stream_id not in self.paused]
        if len(live) > 1 and self.family_streams:
            # a shared round is synchronous: a stream that ran a step ahead lands its queued token first
            for stream, _ in live:
                if stream.stream_id in self._inflight:
                    landed[stream.stream_id] = self._land_inflight(stream)
            live = [(s, c) for s, c in live if not s.finished]
        self._alone = len(live) == 1
        if len(live) > 1 and self.family_streams:
            live = self._take_turns(live)
            self._shared_rounds += 1
            for stream, _ in live:
                self._served[stream.stream_id] = self._shared_rounds
            for stream_id, (got, rows, keep) in self._family_round_streams(live).items():
                landed[stream_id] = landed.get(stream_id, []) + got
        else:
            for stream, cache in live:
                started = time.perf_counter()
                if ((self.family_mtp and stream.drafts) or not self.pipelined
                        or stream.constraint is not None or getattr(stream, "probabilities", None) is not None):
                    got, rows, keep = self._family_round(stream, cache)
                else:
                    got, rows, keep = self._pipelined_round(stream, cache)
                landed[stream.stream_id] = landed.get(stream.stream_id, []) + got
                stream.min_rows = rows if not stream.min_rows else min(stream.min_rows, rows)
                ms = (time.perf_counter() - started) * 1e3
                from tensorfold.engine.lane_engine import RoundStats

                self.round_stats.append(RoundStats(
                    streams=1, width=rows, rows=rows, ragged=False, rollbacks=int(0 < keep < rows),
                    committed=len(got), forward_ms=ms, finalize_ms=0.0, rollback_ms=0.0, total_ms=ms,
                    started_at=started))
        for stream, cache in self._live:
            if stream.finished:
                stream.finished_at = time.perf_counter()
                if self._r10_telemetry:
                    hp = self._hybrid_proposer(stream)
                    if hp is not None:
                        t = hp.telemetry()
                        print(f"[r10] {stream.stream_id} rounds={stream.rounds} tok={len(stream.emitted)} "
                              f"acc={stream.accepted}/{stream.drafted} a1={t['anchor1_rounds']} "
                              f"a2={t['anchor2_rounds']}/{t['anchor2_probes']} dir={t['direct_rounds']} "
                              f"extra_acc={t['hybrid_extra_accepted']}/{t['hybrid_extra_proposed']}", flush=True)
                self._release_stream_state(stream.stream_id)
                if self._keeps_decoded(stream):
                    # one-token rounds leave the last token absorbed when they ran ahead; ``cache_len`` counts it
                    self.finished_caches[stream.stream_id] = (stream.context[: stream.cache_len],
                                                              drop_spares(self.copy_single_cache(cache)))
        self._live = [(s, c) for s, c in self._live if not s.finished]
        return landed

    @staticmethod
    def _forced_next(stream: Any, drawn: Any) -> int | None:
        """The token the thinking budget or a required call's fix writes at the next position instead of ``drawn``."""

        if stream.force:
            return int(stream.force.pop(0))
        if stream.think_cut([-1]) == 0:
            return stream.start_close()
        gate = stream.call_gate
        hit = gate.cut([int(drawn.item())]) if gate is not None and gate.watching else None   # read only then
        if hit is None:
            return None
        stream.force = list(hit[1][1:])
        return int(hit[1][0])

    def _copy_proposal(self, stream: Any, min_match: int | None = None) -> list[int]:
        """Propose copied spans backed by ``enter_match`` matching tokens or a tool call's known structure."""

        if stream.proposer is None or self.max_copy <= 0 or stream.force:
            return []
        try:
            width = self._copy_width.get(stream.stream_id, self.first_copy) if self._alone else self.first_copy
            copied = [int(t) for t in stream.proposer.propose(stream.context, min(width, stream.draft_room - 1))]
        except Exception:  # noqa: BLE001 - a proposer must never break a stream
            return []
        need = self.enter_match if min_match is None else min_match
        if len(copied) < 2 or int(getattr(stream.proposer, "last_match", 0) or 0) < need:
            return []
        return copied

    def _pipelined_round(self, stream: Any, cache: list[Any]) -> tuple[list[int], int, int]:
        """One token, the next forward queued first; a copied continuation ahead switches to verify windows."""

        import mlx.core as mx

        mode = self._mode.get(stream.stream_id, "pipe")
        if mode in ("verify", "exit"):
            proposal = self._copy_proposal(stream) if mode == "verify" and self.family_width >= 2 else []
            if proposal:
                got, rows, keep = self._family_round(stream, cache, copied=proposal)
                if keep == 1 or stream.force:
                    self._mode[stream.stream_id] = "exit"
                return got, rows, keep
            # nothing to copy: back to steps queued ahead (this one lands next round)
            self._mode[stream.stream_id] = "pipe"
            self._queue_next(stream, cache, mx.array([stream.pending[-1]], dtype=mx.uint32))
            return [], 1, 1
        current = self._inflight.pop(stream.stream_id)
        forced = self._forced_next(stream, current)
        if forced is not None:
            current = mx.array([forced], dtype=mx.uint32)   # the thinking budget's or the call's token, not the sample
        if mode == "drain":
            token = int(current.item())                     # the last queued step: no new one
            self._mode[stream.stream_id] = "verify"
        else:
            self._queue_next(stream, cache, current)        # the GPU starts the next step first
            token = int(current.item())
        stream.rounds += 1
        got = stream.commit([token])
        stream.pending = [token]
        if (self.family_width >= 2 and self._mode.get(stream.stream_id, "pipe") == "pipe" and not stream.finished
                and stream.drafts and self._copy_proposal(stream)):
            self._mode[stream.stream_id] = "drain"          # a copy window is ahead: land the queued step
        return got, 1, 1

    def _plan_window(self, stream: Any, copied: list[int] | None = None
                     ) -> tuple[str, Any, list[int], list[int] | None]:
        """Return (kind, drafts, forced, parents), prioritizing forced tokens then copies then head drafts; tree parents precede children and -1 denotes the pending row."""

        import mlx.core as mx

        queued = self._next.pop(stream.stream_id, None)
        forced = []
        if stream.force:
            width = min(self.base_width, self.batch_rows) if stream.drafts else 1
            forced = stream.force[:width - 1]
            del stream.force[:len(forced)]
            return "forced", forced, forced, None
        if stream.drafts and isinstance(queued, tuple) and len(queued) == 3 and queued[0] == "hybrid":
            _, hdrafts, hmeta = queued
            self._hybrid_meta[stream.stream_id] = hmeta
            if hdrafts:
                return "hybrid", hdrafts, forced, hmeta.get("parents")
        hp = self._hybrid_proposer(stream)
        use_legacy_copy = not (hp is not None and self.family_mtp and stream.drafts)
        if copied is None:
            if use_legacy_copy:
                copied = [] if not stream.drafts else self._copy_proposal(stream)
            else:
                copied = []
        if copied:
            return "copy", copied, forced, None
        if stream.drafts and queued is not None:
            parents = None
            if isinstance(queued, tuple):
                queued, tree = queued
                tree = [int(q) for q in tree]
                parents = None if tree == list(range(-1, len(tree) - 1)) else tree
                if parents is not None:
                    queued = [int(t) for t in (queued.tolist() if isinstance(queued, mx.array) else queued)]
            count = int(queued.shape[0]) if isinstance(queued, mx.array) else len(queued)
            if count:
                return "head", queued, forced, parents
        return "none", [], forced, None

    def _constrained(self, stream: Any, kind: str, drafts: Any, forced: list[int], parents: list[int] | None
                     ) -> tuple[str, Any, list[int], list[int] | None]:
        """The window a reply's grammar keeps (drafts it rejects are cut) and each row's mask, kept for the draw."""

        import mlx.core as mx

        from tensorfold.engine.grammar import GrammarError

        tokens = [int(t) for t in (drafts.tolist() if isinstance(drafts, mx.array) else drafts)]
        rows = self._row_parents(1 + len(tokens), parents)
        try:
            window = stream.constraint.window([int(stream.pending[-1]), *tokens], rows)
            if kind == "forced" and len(window.tokens) != len(rows):
                raise GrammarError("the reply's grammar rejects a forced token")
        except GrammarError as exc:                          # this stream ends; its one row lands nothing
            stream.fail(exc)
            return "none", [], [], None
        self._grammar_window[stream.stream_id] = window
        kept = [q - 1 if q > 0 else -1 for q in window.parents[1:]]
        tree = None if parents is None else kept
        return kind, window.tokens[1:], forced if kind != "forced" else window.tokens[1:], tree

    @staticmethod
    def _window_tokens(stream: Any, drafts: Any) -> Any:
        """The window's input tokens [rows] (uint32): the pending token, then the drafts."""

        import mlx.core as mx

        pending = mx.array([stream.pending[-1]], dtype=mx.uint32)
        if isinstance(drafts, mx.array):
            return mx.concatenate([pending, drafts.astype(mx.uint32)])
        return mx.array([stream.pending[-1], *[int(t) for t in drafts]], dtype=mx.uint32)

    @staticmethod
    def _row_parents(rows: int, parents: list[int] | None) -> list[int]:
        """Each window row's parent row (row 0 is the pending token): a chain when ``parents`` is None."""

        if parents is None:
            return [-1, *range(rows - 1)]
        return [-1, *[0 if q < 0 else q + 1 for q in parents]]

    def _conclude(self, stream: Any, kind: str, forced: list[int], sampled: list[int], window: list[int],
                  rows_parents: list[int]) -> tuple[list[int], list[int], int | None, list[int]]:
        """Commit the target-sampled path after the thinking-budget cut, returning landed tokens, kept rows, the cut, and each kept row's following token."""

        from tensorfold.kernels.qwen.dense.v1.lane_tree import accept_path, tree_paths

        rows = len(window)
        if kind == "forced":
            path = list(range(rows))
            bonus = stream.force.pop(0) if stream.force else sampled[-1]
            committed = [*forced, bonus]
        else:
            path = accept_path(window, rows_parents, sampled)
            committed = [*[window[r] for r in path[1:]], sampled[path[-1]]]
            if rows > 1:
                accepted = len(path) - 1
                self.drafted += rows - 1
                self.accepted += accepted
                stream.drafted += rows - 1
                stream.accepted += accepted
                if kind == "copy":
                    observe = getattr(stream.proposer, "observe", None)
                    if callable(observe):
                        observe(rows - 1, accepted)
                    if self._alone:
                        width = self._copy_width.get(stream.stream_id, self.first_copy)
                        self._copy_width[stream.stream_id] = (min(self.max_copy, 2 * width + 1)
                                                              if accepted == rows - 1 else self.first_copy)
                elif kind == "hybrid":
                    meta = self._hybrid_meta.pop(stream.stream_id, {})
                    if meta.get("structural"):
                        tp = self._tool_proposer(stream)
                        if tp is not None:
                            tp.observe_structural(accepted)
                        anchor_len = int(meta.get("anchor_len", 0))
                        if anchor_len > 0:
                            self._observe_depth(stream, anchor_len, min(accepted, anchor_len))
                    elif meta.get("mtp_tree"):
                        hp = self._hybrid_proposer(stream)
                        anchor_len = int(meta.get("anchor_len", 0))
                        won_b2 = accepted >= 1 and len(path) >= 2 and path[1] != 1
                        if won_b2:
                            if hp is not None:
                                hp.observe_hybrid({"anchor_len": 1, "bucket": meta.get("bucket", 2)},
                                                  1 + int(meta.get("b2_len", 0)), accepted)
                            self._observe_depth(stream, 1, 1)
                        elif anchor_len > 0:
                            self._observe_depth(stream, anchor_len, min(accepted, anchor_len))
                    else:
                        hp = self._hybrid_proposer(stream)
                        if hp is not None:
                            hp.observe_hybrid(meta, rows - 1, accepted)
                        anchor_len = int(meta.get("anchor_len", 0))
                        if anchor_len > 0:
                            self._observe_depth(stream, anchor_len, min(accepted, anchor_len))
                elif kind == "head":
                    self._observe_depth(stream, max(tree_paths(rows_parents)[0]), accepted)
        cut = stream.think_cut(committed)
        if cut is not None:
            path = path[:cut + 1]
            committed = [*committed[:cut], stream.start_close()]
        elif stream.call_gate is not None and (hit := stream.call_gate.cut(committed)) is not None:
            cut, fix = hit
            path = path[:cut + 1]
            committed = [*committed[:cut], fix[0]]
            stream.force = list(fix[1:])        # the fix's rest, forced like the thinking budget's close
        stream.rounds += 1
        got = stream.commit(committed)
        if stream.finished and len(got) < len(path):
            # Keep only rows whose tokens landed, including budget cuts, so retained caches match committed tokens.
            path = path[:len(got) + 1]
        keep = len(path)
        stream.cache_len += keep
        stream.pending = [committed[keep - 1]]
        return got, path, cut, committed[:keep]

    @staticmethod
    def _two_branch_info(parents: Sequence[int] | None) -> tuple[int, int, int] | None:
        """Return (fork_at, L1, L2) for a 2-branch row_parents layout, or None for chains / general trees."""

        if not parents:
            return None
        n = len(parents)
        if n < 3 or parents[0] != -1 or list(parents) == list(range(-1, n - 1)):
            return None
        l1 = 1
        while l1 < n and parents[l1] == l1 - 1:
            l1 += 1
        if l1 >= n:
            return None
        fork_at = int(parents[l1])
        if not (0 <= fork_at < l1 - 1):
            return None
        for r in range(l1 + 1, n):
            if parents[r] != r - 1:
                return None
        return fork_at, l1, n - l1

    @staticmethod
    def _is_prefix(path: list[int]) -> bool:
        return path == list(range(len(path)))

    def _head_depth(self, stream: Any, budget: int | None = None, *, first_prob: float | None = None) -> int:
        if stream.finished:
            depth = 0
        elif budget is not None:
            depth = budget
        elif self.node_probabilities:
            depth = min(self.most_drafts, max(1, stream.draft_room - 1))
        else:
            depth = self._depth(stream, first_prob=first_prob)
        if stream.force:
            return 0                   # the next round verifies the thinking budget's forced tokens
        if depth and self._hybrid_proposer(stream) is None and self._copy_proposal(stream):
            return 1                   # a copied continuation is ahead: one head draft, in case it is gone
        return depth

    def _plan_next_drafts(self, stream: Any, cache: list[Any], keep: int, m1: int,
                          first_prob: float | None, next_pos: int) -> int:
        """Plan next round's drafts (ToolCall / R10 hybrid / 2-branch tree / adaptive MTP) and return extra MTP steps."""
        import mlx.core as mx

        tp = self._tool_proposer(stream)
        hp = self._hybrid_proposer(stream)
        if not stream.finished and not stream.force:
            room = min(self.family_width - 1, max(0, stream.draft_room - 1))
            if hp is not None:
                hp.sync_index(stream.context, prompt_len=len(stream.prompt_ids))
            if tp is not None and room >= 1:
                tdraft = tp.plan_with_m1(stream.context, m1, room, hybrid=hp)
                if tdraft:
                    self.model.settle(cache, keep, m1, next_pos, stream.sampling, 0)
                    self._next[stream.stream_id] = ("hybrid", tdraft, {"anchor_len": 1, "structural": True})
                    return 0
            if hp is not None and room >= 2:
                d_mtp, mtp_score = self._depth_and_score(stream, first_prob=first_prob)
                rates = self._depth_rates(stream)
                h1 = hp.plan_anchor1(m1, room, rates, mtp_score, self._est_round_ms, first_prob=first_prob)
                if h1 is not None:
                    hdrafts, hmeta = h1
                    self.model.settle(cache, keep, m1, next_pos, stream.sampling, 0)
                    self._next[stream.stream_id] = ("hybrid", hdrafts, hmeta)
                    return 0
                need_a2 = hp.can_anchor2(m1)
                need_tree = ((not need_a2) and getattr(hp, "mtp_tree_enabled", False)
                             and d_mtp >= 3 and room >= 6 and hasattr(hp, "wants_mtp_branch")
                             and hp.wants_mtp_branch(m1, room))
                if d_mtp >= 2 and room >= 2 and (need_a2 or need_tree) and hasattr(self.model, "settle_prefix"):
                    drafts2, streams2 = self.model.settle_prefix(cache, keep, m1, next_pos, stream.sampling, 2)
                    m2 = int(drafts2[1].item()) if isinstance(drafts2, mx.array) else int(drafts2[1])
                    if need_a2:
                        h2 = hp.plan_anchor2(m1, m2, room, rates, mtp_score, self._est_round_ms, first_prob=first_prob)
                        if h2 is not None:
                            hdrafts2, hmeta2 = h2
                            self._next[stream.stream_id] = ("hybrid", hdrafts2, hmeta2)
                            return 1
                    if (d_mtp >= 3 and room >= 6 and hp.wants_mtp_tree(m1, m2, room)
                            and hasattr(self.model, "continue_settle")):
                        d_b1 = min(d_mtp, room - 3)
                        drafts_b1 = self.model.continue_settle(
                            cache, [m1, m2], streams2, next_pos, stream.sampling, d_b1 - 2
                        )
                        mtp_list = [int(t) for t in (drafts_b1.tolist()
                                                     if isinstance(drafts_b1, mx.array) else drafts_b1)]
                        ht = hp.plan_mtp_ngram_tree(m1, mtp_list, rates, room, mtp_score, self._est_round_ms,
                                                    first_prob=first_prob)
                        if ht is not None:
                            hdrafts_t, hmeta_t = ht
                            d_used = int(hmeta_t.get("anchor_len", d_b1))
                            self._next[stream.stream_id] = ("hybrid", hdrafts_t, hmeta_t)
                            return max(0, d_used - 1)
                        self._next[stream.stream_id] = drafts_b1
                        return max(0, d_b1 - 1)
                    if d_mtp > 2 and streams2 is not None and hasattr(self.model, "continue_settle"):
                        self._next[stream.stream_id] = self.model.continue_settle(
                            cache, [m1, m2], streams2, next_pos, stream.sampling, d_mtp - 2
                        )
                        return d_mtp - 1
                    self._next[stream.stream_id] = [m1, m2]
                    return 1
                if getattr(self.model, "use_draft_probs", False):
                    self._next[stream.stream_id] = self.model.settle(
                        cache, keep, m1, next_pos, stream.sampling, d_mtp, first_prob=first_prob
                    )
                else:
                    self._next[stream.stream_id] = self.model.settle(
                        cache, keep, m1, next_pos, stream.sampling, d_mtp
                    )
                return max(0, d_mtp - 1)
        d_mtp = self._head_depth(stream, first_prob=first_prob)
        if getattr(self.model, "use_draft_probs", False):
            self._next[stream.stream_id] = self.model.settle(
                cache, keep, m1, next_pos, stream.sampling, d_mtp, first_prob=first_prob
            )
        else:
            self._next[stream.stream_id] = self.model.settle(
                cache, keep, m1, next_pos, stream.sampling, d_mtp
            )
        return max(0, d_mtp - 1)

    def _settle_first_round(self, stream: Any, cache: list[Any], firsts: Any, first_probs: Any) -> Any:
        """Resolve Round 1 drafts after prefill using ToolCall / R10 hybrid / adaptive MTP."""
        m1 = int(firsts.reshape(-1)[0].item())
        fp = (int(first_probs.reshape(-1)[0].item()) * 1e-6) if first_probs is not None else None
        self._plan_next_drafts(stream, cache, 1, m1, fp, stream.cache_len + 1)
        return self._next.pop(stream.stream_id)

    def _draft_late(self, stream: Any, cache: list[Any], position: int, follow: list[int], rows: list[int],
                    budget: int | None = None) -> None:
        """Read kept forward rows with their following tokens and queue the next round's drafts."""

        import mlx.core as mx

        model = self.model
        where = ({"start": rows[0]} if rows == list(range(rows[0], rows[0] + len(rows))) else {"rows": list(rows)})
        use_probs = (budget is None and self._alone and bool(getattr(model, "use_draft_probs", False))
                     and not stream.finished and not stream.force)
        if use_probs:
            head_toks, head_probs = model.speculate(cache, mx.array(follow, dtype=mx.uint32), position,
                                                    stream.sampling, **where, last_only=True, with_prob=True)
            m1 = int(head_toks.reshape(-1)[-1].item())
            fp = int(head_probs.reshape(-1)[-1].item()) * 1e-6
            self._plan_next_drafts(stream, cache, len(follow), m1, fp, stream.cache_len + 1)
            return
        heads = model.speculate(cache, mx.array(follow, dtype=mx.uint32), position, stream.sampling, **where,
                                last_only=True)
        if budget is None and self._alone and not stream.finished and not stream.force:
            m1 = int(heads.reshape(-1)[-1].item())
            self._plan_next_drafts(stream, cache, len(follow), m1, None, stream.cache_len + 1)
            return
        depth = self._head_depth(stream, budget)
        self._next[stream.stream_id] = model.settle(cache, len(follow), heads[-1], stream.cache_len + 1,
                                                    stream.sampling, depth)

    def _family_round(self, stream: Any, cache: list[Any], copied: list[int] | None = None
                      ) -> tuple[list[int], int, int]:
        """Verify pending and drafted tokens together, keeping drafts until the first sample mismatch; return committed tokens, rows, and kept rows."""

        import mlx.core as mx

        model = self.model
        started = time.perf_counter()
        position = stream.cache_len
        from tensorfold.kernels.qwen.dense.v1.lane_tree import tree_paths

        kind, drafts, forced, parents = self._plan_window(stream, copied)
        if kind == "head" and self.node_probabilities:
            plan = [stream, cache, position, kind, drafts, forced, parents]
            self._allocate([plan])
            kind, drafts, parents = plan[3], plan[4], plan[6]
        if stream.constraint is not None:                    # after the rows are allocated: the window verified
            kind, drafts, forced, parents = self._constrained(stream, kind, drafts, forced, parents)
        inputs = self._window_tokens(stream, drafts)
        fused = getattr(model, "fused", None)
        if fused is not None:
            fused._host_window_hint = (inputs, int(stream.pending[-1]), drafts)
        rows = int(inputs.shape[0])
        rows_parents = self._row_parents(rows, parents)
        depths = tree_paths(rows_parents)[0]
        tree = {} if parents is None else {"parents": rows_parents}
        hidden = model.hidden(inputs.reshape(1, rows), cache, **tree)
        window = self._grammar_window.pop(stream.stream_id, None)
        probs = getattr(stream, "probabilities", None)
        logits = None
        cert_ok = None
        fast_stage1 = getattr(model, "head_greedy_stage1", None)
        use_fast = stream.sampling is None and window is None and probs is None and callable(fast_stage1)
        fast_res = fast_stage1(hidden) if use_fast else None
        if fast_res is not None:
            tokens, cert_ok = fast_res
        else:
            logits = model.head(hidden)
            logits = logits.reshape(logits.shape[1:])            # [R, V] as a view (MLX's [0] is a gather)
            if window is not None:                               # each row masked along its own path
                logits = stream.constraint.mask(logits, window)
            tokens = self._draw(logits, stream.sampling, [position + 1 + d for d in depths])
        tree_info = None if parents is None else self._two_branch_info(rows_parents)
        speculate = (self.family_mtp and stream.drafts and kind != "forced" and self.speculate_early
                     and (parents is None or tree_info is not None))
        spec_rows = tree_info[1] if tree_info is not None else rows
        use_probs = speculate and bool(getattr(model, "use_draft_probs", False))
        parts = [tokens]
        if cert_ok is not None:
            parts.append(cert_ok.astype(tokens.dtype))
        if speculate:
            # the head's first draft for every Branch-1 row, queued behind the verify before anything is read
            if use_probs:
                firsts, first_probs = model.speculate(cache, tokens[:spec_rows], position, stream.sampling, with_prob=True)
                parts.append(firsts.astype(tokens.dtype))
                parts.append(first_probs.astype(tokens.dtype))
            else:
                firsts = model.speculate(cache, tokens[:spec_rows], position, stream.sampling)
                parts.append(firsts.astype(tokens.dtype))
        if isinstance(drafts, mx.array):
            parts.append(drafts.astype(tokens.dtype))
        cat = mx.concatenate(parts) if len(parts) > 1 else tokens
        hp = self._hybrid_proposer(stream) if (self.family_mtp and stream.drafts and speculate) else None
        if hp is not None or speculate:
            # Kick verify+head+speculate onto GPU IMMEDIATELY so prepare_settle & sync_index overlap 100% with GPU!
            mx.async_eval(cat)
        if speculate:
            prepare = getattr(model, "prepare_settle", None)
            if prepare is not None and not (self._r10_skip_prepare and kind == "hybrid" and rows >= 4):
                # the chain's first step built while the GPU verifies
                prepare(cache, firsts, position, stream.sampling)
        if hp is not None:
            hp.sync_index(stream.context, prompt_len=len(stream.prompt_ids))
        built = time.perf_counter()
        values = [int(t) for t in cat.tolist()]
        read = time.perf_counter()
        sampled = values[:rows]
        off = rows
        if cert_ok is not None:
            ok_flags = values[off:off + rows]
            off += rows
            lmh = getattr(model, "_fast_lmhead", None)
            bad = [r for r, ok in enumerate(ok_flags) if not ok]
            if lmh is not None:
                lmh.stats["certified"] += rows - len(bad)
                lmh.stats["overflow"] += len(bad)
            if bad:
                h_flat = hidden.reshape(-1, hidden.shape[-1])
                fix = model.head_greedy_fallback(h_flat[mx.array(bad, dtype=mx.int32)])
                changed = False
                for r_idx, val in zip(bad, [int(v) for v in fix.tolist()]):
                    if sampled[r_idx] != val:
                        sampled[r_idx] = val
                        changed = True
                        if lmh is not None:
                            lmh.stats["fallback_changed"] += 1
                if changed and speculate:
                    model.unspeculate(cache)
                    speculate = False
                    use_probs = False
        firsts = values[off:off + spec_rows] if speculate else []
        if speculate:
            off += spec_rows
        first_probs_vals = values[off:off + spec_rows] if use_probs else []
        proposed = values[-(rows - 1):] if isinstance(drafts, mx.array) and rows > 1 else [int(t) for t in drafts]
        window = [int(stream.pending[-1]), *proposed]          # the rows' tokens, the pending one first
        got, path, cut, follow = self._conclude(stream, kind, forced, sampled, window, rows_parents)
        if probs is not None and logits is not None and got:
            from tensorfold.engine.probabilities import capture_mlx

            start_pos = len(stream.prompt_ids) + len(stream.emitted) - len(got)
            capture_mlx(logits, got, [start_pos + j for j in range(len(got))], probs,
                        rows=[path[j] for j in range(len(got))])
            del logits
        keep = len(path)
        if keep < rows or parents is not None:      # a tree commits in keep_rows, even one kept whole
            model.keep_rows(cache, rows, keep if self._is_prefix(path) else path)
        if self.family_mtp and stream.drafts:
            extra_mtp_paid = 0
            if speculate and cut is None and self._is_prefix(path):
                m1 = firsts[path[-1]]
                fp = (first_probs_vals[path[-1]] * 1e-6) if use_probs else None
                extra_mtp_paid = self._plan_next_drafts(stream, cache, keep, m1, fp, stream.cache_len + 1)
            else:
                # late speculation, a forced round, a non-prefix tree winner, or a budget cut
                if speculate:
                    model.unspeculate(cache)
                self._draft_late(stream, cache, position, follow, path)
            round_ms = (time.perf_counter() - started) * 1e3
            if self._r10_cal_prior:
                self._observe_r10_overhead(rows, extra_mtp_paid, round_ms, initializing=stream.rounds == 1)
            elif kind == "head":
                self._observe_cost(len(proposed), round_ms, initializing=stream.rounds == 1)
        if _PROFILE:
            self._profile(rows, built - started, read - built, time.perf_counter() - read)
        ms = (time.perf_counter() - started) * 1e3
        if kind == "head":
            self._observe_overhead(1, rows, ms)
        if _ROUND_LOG:
            with open(_ROUND_LOG, "a") as handle:
                handle.write(f"{position} {kind} {rows} {keep} {ms:.2f}\n")
        return got, rows, keep

    def _profile(self, rows: int, build: float, wait: float, after: float) -> None:
        acc = self.__dict__.setdefault("_prof", [0, 0.0, 0.0, 0.0, 0.0])
        acc[0] += 1
        acc[1] += rows
        acc[2] += build * 1e3
        acc[3] += wait * 1e3
        acc[4] += after * 1e3
        if acc[0] >= 200:
            n = acc[0]
            print(f"[lanes] family rounds: {acc[1] / n:.2f} rows, build {acc[2] / n:.2f} ms, wait for the GPU "
                  f"{acc[3] / n:.2f}, after the read {acc[4] / n:.2f} (mean of {n})", flush=True)
            self._prof = [0, 0.0, 0.0, 0.0, 0.0]

    def _release_stream_state(self, stream_id: str) -> None:
        for table in (self._inflight, self._next, self._mode, self._depth_state, self._served, self._granted,
                      self._grammar_window, self._copy_width, self._hybrid_meta):
            table.pop(stream_id, None)

    def _family_reset(self) -> None:
        self._live = []
        self._inflight = {}
        self._next = {}
        self._mode = {}
        self._depth_state = {}
        self._served = {}
        self._granted = {}
        self._grammar_window = {}
        self._copy_width = {}
        self._hybrid_meta = {}

    def _family_summary(self) -> dict[str, Any]:
        return {"engine": "lanes", "family": True, "rounds": len(self.round_stats), "streams": len(self.streams),
                "drafted": self.drafted, "accepted": self.accepted, "exact_width": self.family_width}
