"""Hybrid MTP-Anchored + Suffix/N-Gram Prompt & Output Lookup Drafter (R10).

Combines zero-GPU-cost incremental n-gram/suffix lookup over prompt + committed output
with Qwen4's free 1-step MTP prediction (`m1`, computed during verify+speculate) and
optional 2-step MTP disambiguation (`[m1, m2]`).

Every proposed draft is verified by the main model under exact position-keyed sampling,
so the generated token distribution and greedy token sequences are 100% bit-exact lossless.
"""

from __future__ import annotations

import os
from collections import defaultdict
from typing import Any, Callable, Sequence


def _env_flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in ("0", "false", "no", "off", "")


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)))
    except ValueError:
        return default


# Shared cache of token-id -> (stripped_char_len, normalized_lower_str) per tokenizer instance.
_NORM_CACHE: dict[int, dict[int, tuple[int, str]]] = {}


def _norm_token(raw: str) -> tuple[int, str]:
    # Byte-level BPE space ('Ġ' = \u0120) and newline ('Ċ' = \u010a) + whitespace strip.
    s = raw.replace("\u0120", " ").replace("\u010a", "\n").strip()
    return len(s), s.lower() if len(s) >= 2 else ""


class HybridNGramProposer:
    """Fast incremental 1/2/N-gram suffix index with MTP-anchored cost-gated hybrid drafting.

    Also implements the legacy `SuffixLookupProposer` protocol (`propose`, `observe`, `telemetry`,
    `last_match`, `last_confident`) so callers like `ToolCallProposer` and direct-copy modes work seamlessly.
    """

    name = "hybrid-mtp-ngram"

    def __init__(
        self,
        *,
        min_match: int = 2,
        max_extension: int = 48,
        tokenizer: Any = None,
        silence_rounds: int = 16,
        window: int = 4,
    ) -> None:
        self.min_match = max(1, int(min_match))
        self.max_extension = int(max_extension)
        self.tokenizer = tokenizer
        self.silence_rounds = int(silence_rounds)
        self.window = max(1, int(window))

        # Configurable via env vars for clean reproducible sweeps
        self.enabled = _env_flag("TF_R10_ENABLED", "1")
        self.mode = os.environ.get("TF_R10_MODE", "anchored").strip().lower()  # anchored | direct | hybrid_override
        self.min_n = max(1, _env_int("TF_R10_MIN_N", 2))
        self.max_draft = max(1, _env_int("TF_R10_MAX_DRAFT", 14))
        self.cost_gate = _env_flag("TF_R10_COST_GATE", "1")
        self.ml1_mode = os.environ.get("TF_R10_ML1", "long").strip().lower()  # long | all | 0
        self.ml1_min_prompt = _env_int("TF_R10_ML1_MIN_PROMPT", 512)
        self.ml1_max_occ = _env_int("TF_R10_ML1_MAX_OCC", 4)
        self.ml1_min_chars = _env_int("TF_R10_ML1_MIN_CHARS", 3)
        self.allow_norm = _env_flag("TF_R10_NORM", "1")
        self.use_anchor2 = _env_flag("TF_R10_ANCHOR2", "0")
        self.anchor2_max_occ = _env_int("TF_R10_ANCHOR2_MAX_OCC", 128)
        self.policy = os.environ.get("TF_R10_POLICY", "longest_freq").strip().lower()
        self.uniq_ml2 = _env_flag("TF_R10_UNIQ_ML2", "1")
        self.mtp_margin = _env_float("TF_R10_MTP_MARGIN", 0.98)
        self.ng_decay = _env_float("TF_R10_NG_DECAY", 0.90)
        self.sync2_penalty_ms = _env_float("TF_R10_SYNC2_MS", 0.45)
        self.direct_override_ml = _env_int("TF_R10_DIRECT_OVERRIDE", 0)  # 0 = off (m1 beats n0 105-to-2!)

        # Per-bucket survival priors & max extra token caps
        p1 = _env_float("TF_R10_P1", 0.62)
        p2 = _env_float("TF_R10_P2", 0.56)
        p3 = _env_float("TF_R10_P3", 0.78)
        p4 = _env_float("TF_R10_P4", 0.90)
        self._ng_priors = {1: p1, 2: p2, 3: p3, 4: p4}
        self._ng_caps = {
            1: min(self.max_draft, _env_int("TF_R10_CAP1", 5)),
            2: min(self.max_draft, _env_int("TF_R10_CAP2", 4)),
            3: min(self.max_draft, _env_int("TF_R10_CAP3", 8)),
            4: min(self.max_draft, _env_int("TF_R10_CAP4", 14)),
        }
        self._ng_rates: dict[int, list[float]] = {
            b: [max(0.35, self._ng_priors[b] * (self.ng_decay ** j)) for j in range(15)]
            for b in (1, 2, 3, 4)
        }
        self._ng_rate_lr = _env_float("TF_R10_NG_LR", 0.20)
        self._ng_rate_lr_neg = _env_float("TF_R10_NG_LR_NEG", 0.35)
        self.ml2_min_dom = _env_float("TF_R10_ML2_MIN_DOM", 1.0 if self.uniq_ml2 else 0.0)
        self.streak_boost = _env_flag("TF_R10_STREAK", "1")
        self._copy_streak: int = 0

        # Incremental suffix index state
        self._tokens: list[int] = []
        self._idx1: dict[int, list[int]] = defaultdict(list)
        self._idx2: dict[tuple[int, int], list[int]] = defaultdict(list)
        self._idx_norm1: dict[str, list[int]] = defaultdict(list)
        self._norm_indexed: int = 0
        self._prompt_len: int = 0
        self._tail_check: tuple[int, ...] = ()

        # Legacy proposer fields
        self.last_match: int = 0
        self.last_confident: bool = False
        self._recent: list[int] = []
        self._silent_for: int = 0

        # Telemetry
        self.proposals: int = 0
        self.proposed_tokens: int = 0
        self.judged_tokens: int = 0
        self.accepted_tokens: int = 0
        self.silenced_rounds: int = 0
        self.anchor1_rounds: int = 0
        self.anchor2_rounds: int = 0
        self.anchor2_probes: int = 0
        self.direct_rounds: int = 0
        self.hybrid_extra_proposed: int = 0
        self.hybrid_extra_accepted: int = 0

    def _reset_index(self) -> None:
        self._tokens = []
        self._idx1 = defaultdict(list)
        self._idx2 = defaultdict(list)
        self._idx_norm1 = defaultdict(list)
        self._norm_indexed = 0
        self._tail_check = ()

    def _get_norm_info(self, tids: Sequence[int]) -> dict[int, tuple[int, str]]:
        tok = self.tokenizer
        if tok is None:
            return {}
        key = id(tok)
        cache = _NORM_CACHE.get(key)
        if cache is None:
            cache = _NORM_CACHE[key] = {}
        missing = [t for t in set(tids) if t not in cache]
        if missing:
            conv = getattr(tok, "convert_ids_to_tokens", None)
            if callable(conv):
                try:
                    raws = conv(missing)
                    for t, r in zip(missing, raws):
                        cache[t] = _norm_token(r) if isinstance(r, str) else (0, "")
                except Exception:
                    for t in missing:
                        cache[t] = (0, "")
        return cache

    def sync_index(self, context: Sequence[int], prompt_len: int = 0) -> None:
        """Incrementally index any new tokens appended to ``context``. Safe to call while GPU runs."""

        n = len(context)
        if prompt_len and not self._prompt_len:
            self._prompt_len = int(prompt_len)
        cur_n = len(self._tokens)
        if n < cur_n or (cur_n >= 3 and tuple(int(t) for t in context[cur_n - 3 : cur_n]) != self._tail_check):
            self._reset_index()
            cur_n = 0
        if n > cur_n:
            toks = self._tokens
            idx1 = self._idx1
            idx2 = self._idx2
            new_slice = [int(t) for t in context[cur_n:n]]
            toks.extend(new_slice)
            for pos in range(cur_n, n):
                t = toks[pos]
                idx1[t].append(pos)
                if pos >= 1:
                    idx2[(toks[pos - 1], t)].append(pos)
            if n >= 3:
                self._tail_check = (toks[n - 3], toks[n - 2], toks[n - 1])
            elif n > 0:
                self._tail_check = tuple(toks)

        # Lazily populate normalized 1-gram index only when ml1 + norm is active for this stream
        need_norm = (
            self.allow_norm
            and self.tokenizer is not None
            and (self.ml1_mode == "all" or (self.ml1_mode == "long" and max(self._prompt_len, n) >= self.ml1_min_prompt))
        )
        if need_norm and n > self._norm_indexed:
            toks = self._tokens
            cache = self._get_norm_info(toks[self._norm_indexed : n])
            idx_norm = self._idx_norm1
            for pos in range(self._norm_indexed, n):
                info = cache.get(toks[pos])
                if info and info[1]:
                    idx_norm[info[1]].append(pos)
            self._norm_indexed = n

    def _ml1_active(self) -> bool:
        if self.ml1_mode in ("0", "false", "off", "none", ""):
            return False
        if self.ml1_mode == "all":
            return True
        return max(self._prompt_len, len(self._tokens)) >= self.ml1_min_prompt

    def query_suffix(
        self,
        extra: Sequence[int],
        max_draft: int,
        *,
        min_match: int | None = None,
        allow_ml1: bool = False,
    ) -> tuple[list[int], int, int, int]:
        """Match suffix of ``self._tokens + extra`` inside ``self._tokens``.

        Returns ``(continuation, match_len, n_distinct_next_at_best_ml, hits_at_best_ml)``.
        """

        toks = self._tokens
        n_base = len(toks)
        if n_base < 2 or max_draft <= 0:
            return [], 0, 0, 0, 0
        ext_len = len(extra)
        need_min = self.min_n if min_match is None else int(min_match)

        # Last two tokens of virtual sequence (self._tokens + extra)
        if ext_len == 0:
            t_prev, t_last = toks[-2], toks[-1]
        elif ext_len == 1:
            t_prev, t_last = toks[-1], int(extra[0])
        else:
            t_prev, t_last = int(extra[-2]), int(extra[-1])

        # 1. Exact 2+ gram lookup via idx2[(t_prev, t_last)]
        positions = self._idx2.get((t_prev, t_last))
        if positions:
            best_ml = 0
            cands: list[tuple[int, int, int]] = []
            max_ext = self.max_extension
            total_len = n_base + ext_len
            # Scan up to the 256 most recent occurrences (newest first)
            scan = positions[-256:] if len(positions) > 256 else positions
            for pos in reversed(scan):
                end = pos + 1
                if end >= n_base:
                    continue
                ml = 2
                limit = min(max_ext, end, total_len)
                while ml < limit:
                    # Compare toks[end - 1 - ml] vs (toks + extra)[total_len - 1 - ml]
                    v_idx = total_len - 1 - ml
                    v_tok = toks[v_idx] if v_idx < n_base else int(extra[v_idx - n_base])
                    if toks[end - 1 - ml] != v_tok:
                        break
                    ml += 1
                if ml >= need_min:
                    cands.append((ml, end, toks[end]))
                    if ml > best_ml:
                        best_ml = ml
                    if ml >= max_ext:
                        break
            if cands:
                if self.policy == "recent":
                    best_ml, best_end, _ = cands[0]
                    top = [c for c in cands if c[0] >= need_min]
                    nexts = {nt for _, _, nt in top}
                    return toks[best_end : min(n_base, best_end + max_draft)], best_ml, len(nexts), 1, len(top)

                top = [c for c in cands if c[0] == best_ml]
                next_counts: dict[int, int] = defaultdict(int)
                for _, _, nt in top:
                    next_counts[nt] += 1
                if self.policy == "longest_freq":
                    best_nxt = max(
                        next_counts.keys(),
                        key=lambda t: (next_counts[t], max(e for _, e, nt in top if nt == t)),
                    )
                    best_end = next(e for _, e, nt in top if nt == best_nxt)
                    dom_count = next_counts[best_nxt]
                else:
                    # longest_recent: top[0] is most recent among longest matches
                    best_end = top[0][1]
                    dom_count = next_counts[top[0][2]]
                return toks[best_end : min(n_base, best_end + max_draft)], best_ml, len(next_counts), dom_count, len(top)

        # 2. Optional unique-entity 1-token anchor on m1 (ext_len == 1)
        if allow_ml1 and ext_len == 1 and self._ml1_active():
            t = t_last
            cache = self._get_norm_info([t]) if self.tokenizer is not None else {}
            t_len, t_norm = cache.get(t, (self.ml1_min_chars, ""))

            if t_len >= self.ml1_min_chars:
                pos1 = self._idx1.get(t)
                if pos1 and len(pos1) <= self.ml1_max_occ:
                    valid = [p + 1 for p in pos1 if p + 1 < n_base]
                    if valid:
                        nexts = {toks[e] for e in valid}
                        if len(nexts) == 1:
                            e = valid[-1]
                            return toks[e : min(n_base, e + max_draft)], 1, 1, len(valid), len(valid)

            if self.allow_norm and t_norm and len(t_norm) >= max(3, self.ml1_min_chars):
                posn = self._idx_norm1.get(t_norm)
                if posn and len(posn) <= self.ml1_max_occ:
                    valid = [p + 1 for p in posn if p + 1 < n_base]
                    if valid:
                        nexts = {toks[e] for e in valid}
                        if len(nexts) == 1:
                            e = valid[-1]
                            return toks[e : min(n_base, e + max_draft)], 1, 1, len(valid), len(valid)

        return [], 0, 0, 0, 0

    def can_anchor2(self, m1: int) -> bool:
        """Fast O(1) pre-filter: True iff m1 appeared in history and could start a 2-step n-gram match."""

        if not self.use_anchor2:
            return False
        pos1 = self._idx1.get(int(m1))
        if not pos1 or len(pos1) > self.anchor2_max_occ:
            return False
        n_base = len(self._tokens)
        return any(p + 2 < n_base for p in pos1[-16:])

    def _score_extension(
        self,
        prefix_probs: Sequence[float],
        prop: list[int],
        ml: int,
        ndist: int,
        room: int,
        mtp_steps_paid: int,
        extra_overhead_ms: float,
        round_cost_fn: Callable[[int, int], float],
    ) -> tuple[int, float]:
        """Choose optimal n-gram extension length k in 1..cap maximizing expected tokens/ms."""

        b = min(4, max(1, ml))
        cap_b = self._ng_caps[b]
        if self.streak_boost and self._copy_streak > 0:
            cap_b = min(self.max_draft, cap_b + 4 * self._copy_streak)
        cap_k = min(len(prop), room - len(prefix_probs), cap_b)
        if cap_k < 1:
            return 0, -1.0
        if not self.cost_gate:
            return cap_k, 1e9

        nr = self._ng_rates[b]
        exp_tok = 1.0
        run = 1.0
        for p in prefix_probs:
            run *= float(p)
            exp_tok += run

        best_k, best_sc = 0, -1.0
        for k in range(1, cap_k + 1):
            pk = nr[min(k - 1, len(nr) - 1)]
            if b == 2:
                if ndist == 1:
                    pk = min(0.95, pk * 1.08)
                else:
                    pk = pk * 0.80
            if self.streak_boost and self._copy_streak > 0:
                pk = min(0.95, pk + 0.08 * min(self._copy_streak, 2))
            run *= pk
            exp_tok += run
            rows_next = 1 + len(prefix_probs) + k
            cost = round_cost_fn(rows_next, mtp_steps_paid) + extra_overhead_ms
            if cost > 0.0:
                sc = exp_tok / cost
                if sc > best_sc:
                    best_sc = sc
                    best_k = k
        return best_k, best_sc

    def plan_anchor1(
        self,
        m1: int,
        room: int,
        mtp_rates: Sequence[float],
        mtp_score: float,
        round_cost_fn: Callable[[int, int], float],
    ) -> tuple[list[int], dict[str, Any]] | None:
        """Plan an MTP-anchored (0 extra MTP steps) or direct n-gram draft after reading free `m1`."""

        if not self.enabled or room < 2:
            return None

        # Mode: pure direct n-gram ablation (for controlled comparison)
        if self.mode == "direct":
            prop, ml, ndist, dom_c, tot_c = self.query_suffix((), min(self.max_draft, room), allow_ml1=False)
            dom_ratio = dom_c / max(tot_c, 1)
            if len(prop) >= 2 and (ml >= 3 or dom_ratio >= self.ml2_min_dom):
                b = min(4, max(2, ml))
                if self.cost_gate:
                    bk, bsc = self._score_extension((), prop, ml, ndist, room, 0, 0.0, round_cost_fn)
                    if bk < 2 or bsc < mtp_score * self.mtp_margin:
                        return None
                    prop = prop[:bk]
                else:
                    prop = prop[: min(len(prop), self._ng_caps[b], room)]
                self.direct_rounds += 1
                self.proposals += 1
                self.proposed_tokens += len(prop)
                return prop, {"anchor_len": 0, "ml": ml, "bucket": b}
            return None

        # Optional direct strong-match override (off by default because m1 beats n0 105-to-2)
        if self.direct_override_ml > 0:
            dprop, dml, dnd, _, _ = self.query_suffix((), min(self.max_draft, room), min_match=self.direct_override_ml)
            if len(dprop) >= 2 and dprop[0] != m1 and dnd == 1:
                w = min(len(dprop), self._ng_caps[4], room)
                self.direct_rounds += 1
                self.proposals += 1
                self.proposed_tokens += w
                return dprop[:w], {"anchor_len": 0, "ml": dml, "bucket": 4}

        # Primary mode: MTP-Anchored lookup on ctx + [m1] (ZERO extra MTP steps!)
        prop, ml, ndist, dom_c, tot_c = self.query_suffix((m1,), min(self.max_draft, room - 1), allow_ml1=True)
        if not prop:
            return None
        if ml == 2 and (dom_c / max(tot_c, 1)) < self.ml2_min_dom:
            return None

        p1 = float(mtp_rates[0]) if mtp_rates else 0.85
        best_k, best_sc = self._score_extension((p1,), prop, ml, ndist, room, 0, 0.0, round_cost_fn)
        if best_k < 1 or (self.cost_gate and best_sc < mtp_score * self.mtp_margin):
            return None

        draft = [int(m1), *prop[:best_k]]
        b = min(4, max(1, ml))
        self.anchor1_rounds += 1
        self.proposals += 1
        self.proposed_tokens += len(draft)
        self.hybrid_extra_proposed += best_k
        return draft, {"anchor_len": 1, "ml": ml, "bucket": b}

    def plan_anchor2(
        self,
        m1: int,
        m2: int,
        room: int,
        mtp_rates: Sequence[float],
        mtp_score: float,
        round_cost_fn: Callable[[int, int], float],
    ) -> tuple[list[int], dict[str, Any]] | None:
        """Plan a 2-step MTP-disambiguated n-gram draft `[m1, m2] + ngram(ctx + [m1, m2])`."""

        if not self.enabled or not self.use_anchor2 or room < 3:
            return None
        self.anchor2_probes += 1
        prop, ml, ndist, _, _ = self.query_suffix((m1, m2), min(self.max_draft, room - 2), min_match=max(2, self.min_n))
        if not prop:
            return None
        if ml == 2 and ndist > 1:
            return None

        p1 = float(mtp_rates[0]) if len(mtp_rates) >= 1 else 0.85
        p2 = float(mtp_rates[1]) if len(mtp_rates) >= 2 else 0.55
        best_k, best_sc = self._score_extension(
            (p1, p2), prop, ml, ndist, room, 1, self.sync2_penalty_ms, round_cost_fn
        )
        if best_k < 1 or (self.cost_gate and best_sc < mtp_score * self.mtp_margin):
            return None

        draft = [int(m1), int(m2), *prop[:best_k]]
        b = min(4, max(2, ml))
        self.anchor2_rounds += 1
        self.proposals += 1
        self.proposed_tokens += len(draft)
        self.hybrid_extra_proposed += best_k
        return draft, {"anchor_len": 2, "ml": ml, "bucket": b}

    def observe_hybrid(self, meta: dict[str, Any], proposed: int, accepted: int) -> None:
        """Update online per-bucket n-gram survival EMA after verifying a hybrid/copy round."""

        self.judged_tokens += int(proposed)
        self.accepted_tokens += int(accepted)
        anchor_len = int(meta.get("anchor_len", 0))
        bucket = int(meta.get("bucket", 2))
        extra_prop = max(0, int(proposed) - anchor_len)
        extra_acc = max(0, int(accepted) - anchor_len)
        if anchor_len > 0:
            self.hybrid_extra_accepted += extra_acc
        # Track full-acceptance streak for verbatim span ramping
        if extra_prop > 0 and extra_acc == extra_prop:
            self._copy_streak = min(3, self._copy_streak + 1)
        else:
            self._copy_streak = 0
        # Only update n-gram survival rates when the MTP anchor prefix itself was accepted
        if accepted >= anchor_len and extra_prop > 0 and bucket in self._ng_rates:
            nr = self._ng_rates[bucket]
            for j in range(min(extra_prop, len(nr))):
                if extra_acc < j:
                    break
                hit = 1.0 if extra_acc > j else 0.0
                lr = self._ng_rate_lr if hit > 0.5 else self._ng_rate_lr_neg
                nr[j] += lr * (hit - nr[j])

    # -- legacy SuffixLookupProposer interface (used when no MTP head or fallback) --------
    def propose(self, context: Sequence[int], max_draft: int) -> list[int]:
        if max_draft <= 0 or len(context) < self.min_match + 1:
            self.last_match = 0
            self.last_confident = False
            return []
        if self._silent_for > 0:
            self._silent_for -= 1
            self.silenced_rounds += 1
            self.last_match = 0
            self.last_confident = False
            return []
        self.sync_index(context)
        prop, ml, _, _, _ = self.query_suffix((), max_draft, min_match=self.min_match)
        self.last_match = ml
        self.last_confident = ml >= 24
        if prop:
            self.proposals += 1
            self.proposed_tokens += len(prop)
        return prop

    def observe(self, proposed: int, accepted: int) -> None:
        self.judged_tokens += int(proposed)
        self.accepted_tokens += int(accepted)
        if proposed > 0:
            self._recent.append(int(accepted))
            del self._recent[: -self.window]
            if len(self._recent) >= self.window and max(self._recent) == 0:
                self._silent_for = self.silence_rounds
                self._recent = []

    def telemetry(self) -> dict[str, Any]:
        return {
            "proposals": self.proposals,
            "proposed_tokens": self.proposed_tokens,
            "judged_tokens": self.judged_tokens,
            "accepted_tokens": self.accepted_tokens,
            "silenced_rounds": self.silenced_rounds,
            "anchor1_rounds": self.anchor1_rounds,
            "anchor2_rounds": self.anchor2_rounds,
            "anchor2_probes": self.anchor2_probes,
            "direct_rounds": self.direct_rounds,
            "hybrid_extra_proposed": self.hybrid_extra_proposed,
            "hybrid_extra_accepted": self.hybrid_extra_accepted,
        }


__all__ = ["HybridNGramProposer"]
