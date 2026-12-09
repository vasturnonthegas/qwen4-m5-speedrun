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


# Shared cache of token-id -> (stripped_len, norm_key, is_code_id, space_len) per tokenizer instance.
_NORM_CACHE: dict[int, dict[int, tuple[int, str, bool, int]]] = {}
_SPACE_CACHE: dict[int, tuple[int | None, dict[int, int], dict[int, int]]] = {}
_CODE_MARKERS = frozenset({"def", "fn", "pub", "struct", "class", "impl", "import", "const", "async", "return", "self", "{", "\":", "->", "::", "```", "```python", "```rust"})


def _norm_token(raw: str) -> tuple[int, str, bool, int]:
    # Byte-level BPE space ('Ġ' = \u0120) and newline ('Ċ' = \u010a).
    s = raw.replace("\u0120", " ").replace("\u010a", "\n")
    if s and s.strip(" ") == "":
        return 0, "<SP>", False, len(s)
    if s and s.strip("\n") == "":
        return 0, "<NL>" if len(s) == 1 else f"<NL{len(s)}>", False, -len(s)
    st = s.strip()
    n = len(st)
    if not n:
        return 0, "", False, 0
    has_code_sym = ("_" in st or "::" in st or "->" in st or st.startswith(".") or any(c.isdigit() for c in st))
    is_camel = n >= 3 and any(c.isupper() for c in st[1:]) and any(c.islower() for c in st)
    is_code_id = n >= 3 and (has_code_sym or is_camel)
    return n, st, is_code_id, 0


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
        self.max_draft = max(1, _env_int("TF_R10_MAX_DRAFT", 15))
        self.cost_gate = _env_flag("TF_R10_COST_GATE", "1")
        self.ml1_mode = os.environ.get("TF_R10_ML1", "all").strip().lower()  # all | long | 0
        self.ml1_min_prompt = _env_int("TF_R10_ML1_MIN_PROMPT", 64)
        self.ml1_max_occ = _env_int("TF_R10_ML1_MAX_OCC", 4)
        self.ml1_min_chars = _env_int("TF_R10_ML1_MIN_CHARS", 3)
        self.allow_norm = _env_flag("TF_R10_NORM", "1")
        self.use_anchor2 = _env_flag("TF_R10_ANCHOR2", "0")
        self.anchor2_max_occ = _env_int("TF_R10_ANCHOR2_MAX_OCC", 16)
        self.policy = os.environ.get("TF_R10_POLICY", "longest_freq").strip().lower()
        self.uniq_ml2 = _env_flag("TF_R10_UNIQ_ML2", "1")
        self.mtp_margin = _env_float("TF_R10_MTP_MARGIN", 0.95)
        self.ng_decay = _env_float("TF_R10_NG_DECAY", 0.97)
        self.sync2_penalty_ms = _env_float("TF_R10_SYNC2_MS", 0.42)
        self.direct_override_ml = _env_int("TF_R10_DIRECT_OVERRIDE", 0)  # 0 = off (m1 beats n0 105-to-2!)
        self.tree_enabled = _env_flag("TF_HYBRID_TREE", "1")
        self.mtp_tree_enabled = _env_flag("TF_R10_MTP_TREE", "0")

        # True conditional per-step survival priors & max extra token caps aligned to M5 Max tile boundaries
        p1 = _env_float("TF_R10_P1", 0.68)
        p2 = _env_float("TF_R10_P2", 0.70)
        p3 = _env_float("TF_R10_P3", 0.86)
        p4 = _env_float("TF_R10_P4", 0.94)
        self._ng_priors = {1: p1, 2: p2, 3: p3, 4: p4}
        self._ng_caps = {
            1: min(self.max_draft, _env_int("TF_R10_CAP1", 5)),
            2: min(self.max_draft, _env_int("TF_R10_CAP2", 5)),
            3: min(self.max_draft, _env_int("TF_R10_CAP3", 12)),
            4: min(self.max_draft, _env_int("TF_R10_CAP4", 15)),
        }
        step_decay = {1: 0.93, 2: 0.93, 3: self.ng_decay, 4: 0.99}
        floor_p = {1: 0.40, 2: 0.40, 3: 0.55, 4: 0.60}
        self._ng_rates: dict[int, list[float]] = {
            b: [max(floor_p[b], self._ng_priors[b] * (step_decay[b] ** j)) for j in range(15)]
            for b in (1, 2, 3, 4)
        }
        self._ng_rate_lr = _env_float("TF_R10_NG_LR", 0.20)
        self._ng_rate_lr_neg = _env_float("TF_R10_NG_LR_NEG", 0.35)
        self.ml2_min_dom = _env_float("TF_R10_ML2_MIN_DOM", 1.0 if self.uniq_ml2 else 0.0)
        self.tree_min_dom = _env_float("TF_R10_TREE_MIN_DOM", 0.75)
        self.streak_boost = _env_flag("TF_R10_STREAK", "1")
        self._copy_streak: int = 0

        # Incremental suffix index state
        self._tokens: list[int] = []
        self._idx1: dict[int, list[int]] = defaultdict(list)
        self._idx2: dict[tuple[int, int], list[int]] = defaultdict(list)
        self._idx_norm1: dict[str, list[int]] = defaultdict(list)
        self._idx_norm2: dict[tuple[str, str], list[int]] = defaultdict(list)
        self._norm_keys: list[str] = []
        self._norm_indexed: int = 0
        self._prompt_len: int = 0
        self._prompt_is_code: bool = False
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
        self.tree_rounds: int = 0
        self.direct_rounds: int = 0
        self.hybrid_extra_proposed: int = 0
        self.hybrid_extra_accepted: int = 0

    def _reset_index(self) -> None:
        self._tokens = []
        self._idx1 = defaultdict(list)
        self._idx2 = defaultdict(list)
        self._idx_norm1 = defaultdict(list)
        self._idx_norm2 = defaultdict(list)
        self._norm_keys = []
        self._norm_indexed = 0
        self._prompt_is_code = False
        self._tail_check = ()

    def _get_space_tables(self) -> tuple[int | None, dict[int, int], dict[int, int]]:
        tok = self.tokenizer
        if tok is None:
            return None, {}, {}
        key = id(tok)
        cached = _SPACE_CACHE.get(key)
        if cached is not None:
            return cached
        nl_tok: int | None = None
        sp_to_tok: dict[int, int] = {}
        tok_to_sp: dict[int, int] = {}
        enc = getattr(tok, "encode", None)
        if callable(enc):
            try:
                nl_ids = enc("\n", add_special_tokens=False)
                if len(nl_ids) == 1:
                    nl_tok = int(nl_ids[0])
                    for n in range(1, 21):
                        ids = enc("\n" + " " * n, add_special_tokens=False)
                        if len(ids) == 2 and int(ids[0]) == nl_tok:
                            tid = int(ids[1])
                            sp_to_tok[n] = tid
                            tok_to_sp[tid] = n
            except Exception:
                pass
        res = (nl_tok, sp_to_tok, tok_to_sp)
        _SPACE_CACHE[key] = res
        return res

    def _get_norm_info(self, tids: Sequence[int]) -> dict[int, tuple[int, str, bool, int]]:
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
                        cache[t] = _norm_token(r) if isinstance(r, str) else (0, "", False, 0)
                except Exception:
                    for t in missing:
                        cache[t] = (0, "", False, 0)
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

        # Lazily populate normalized 1-gram & 2-gram indices when allow_norm is active
        need_norm = self.allow_norm and self.tokenizer is not None
        if need_norm and n > self._norm_indexed:
            toks = self._tokens
            cache = self._get_norm_info(toks[self._norm_indexed : n])
            idx_norm = self._idx_norm1
            idx_norm2 = self._idx_norm2
            nkeys = self._norm_keys
            for pos in range(self._norm_indexed, n):
                info = cache.get(toks[pos], (0, "", False, 0))
                nk = info[1]
                nkeys.append(nk)
                if nk:
                    if info[0] >= 3:
                        idx_norm[nk].append(pos)
                    if not self._prompt_is_code and nk in _CODE_MARKERS:
                        self._prompt_is_code = True
                if pos >= 1 and nkeys[pos - 1] and nk:
                    idx_norm2[(nkeys[pos - 1], nk)].append(pos)
            self._norm_indexed = n

    def _ml1_active(self) -> bool:
        if self.ml1_mode in ("0", "false", "off", "none", ""):
            return False
        if self.ml1_mode == "all":
            return True
        return max(self._prompt_len, len(self._tokens)) >= self.ml1_min_prompt

    def _is_code_identifier(self, t: int, cache: dict[int, tuple[int, str, bool, int]]) -> bool:
        info = cache.get(t)
        if info is None:
            return True
        n, _, is_code, _ = info
        return bool(is_code or n >= 9)

    def _is_strong_bigram(self, t_prev: int, t_cur: int) -> bool:
        if self.tokenizer is None:
            return True
        cache = self._get_norm_info([t_prev, t_cur])
        i0 = cache.get(t_prev, (0, "", False, 0))
        i1 = cache.get(t_cur, (0, "", False, 0))
        if i0[2] or i1[2]:
            return True
        if self._prompt_is_code and i0[0] >= 2 and i1[0] >= 2 and (i0[1] in _CODE_MARKERS or i1[1] in _CODE_MARKERS):
            return True
        return False

    def _remap_indent(self, raw_prop: list[int], delta: int) -> list[int]:
        if delta == 0:
            return raw_prop
        nl_tok, sp_to_tok, tok_to_sp = self._get_space_tables()
        if nl_tok is None or not sp_to_tok:
            return raw_prop
        out: list[int] = []
        i = 0
        m = len(raw_prop)
        while i < m:
            t = raw_prop[i]
            out.append(t)
            if t == nl_tok and i + 1 < m:
                nxt_sp = tok_to_sp.get(raw_prop[i + 1])
                if nxt_sp is not None:
                    tgt = nxt_sp + delta
                    mapped = sp_to_tok.get(tgt)
                    if mapped is None:
                        break
                    out.append(mapped)
                    i += 2
                    continue
            i += 1
        return out

    def query_candidates(
        self,
        extra: Sequence[int],
        max_draft: int,
        *,
        min_match: int | None = None,
        allow_ml1: bool = False,
    ) -> tuple[list[int], int, int, int, int, list[int], int]:
        """Match suffix of ``self._tokens + extra`` inside ``self._tokens`` with exact, norm/indent, and code-ID anchors.

        Returns ``(continuation, match_len, ndist, dom_count, tot_count, alt_continuation, alt_count)``.
        """

        toks = self._tokens
        n_base = len(toks)
        if n_base < 2 or max_draft <= 0:
            return [], 0, 0, 0, 0, [], 0
        ext_len = len(extra)
        total_len = n_base + ext_len
        need_min = self.min_n if min_match is None else int(min_match)

        if ext_len == 0:
            t_prev, t_last = toks[-2], toks[-1]
        elif ext_len == 1:
            t_prev, t_last = toks[-1], int(extra[0])
        else:
            t_prev, t_last = int(extra[-2]), int(extra[-1])

        def _indent_delta_for(end_pos: int, np_key: str, nl_key: str) -> int:
            nl_tok, _, tok_to_sp = self._get_space_tables()
            if nl_tok is None or not tok_to_sp:
                return 0
            if np_key == "<SP>" and total_len >= 3:
                t_pre_prev = toks[-3] if ext_len == 0 else (toks[-2] if ext_len == 1 else (toks[-1] if ext_len == 2 else int(extra[-3])))
                cur_sp = tok_to_sp.get(t_prev)
                if cur_sp is not None and t_pre_prev == nl_tok and end_pos >= 3 and toks[end_pos - 3] == nl_tok:
                    src_sp = tok_to_sp.get(toks[end_pos - 2])
                    if src_sp is not None:
                        return cur_sp - src_sp
            elif nl_key == "<SP>" and np_key == "<NL>":
                cur_sp = tok_to_sp.get(t_last)
                if cur_sp is not None and end_pos >= 2 and toks[end_pos - 2] == nl_tok:
                    src_sp = tok_to_sp.get(toks[end_pos - 1])
                    if src_sp is not None:
                        return cur_sp - src_sp
            return 0

        def _extract_top_and_alt(cands: list[tuple[int, int, int]], best_ml: int, *, np_key: str = "", nl_key: str = "") -> tuple[list[int], int, int, int, int, list[int], int]:
            if self.policy == "recent":
                best_ml_r, best_end, _ = cands[0]
                top = [c for c in cands if c[0] >= need_min]
                nexts = {nt for _, _, nt in top}
                delta = _indent_delta_for(best_end, np_key, nl_key) if np_key else 0
                prop = self._remap_indent(toks[best_end : min(n_base, best_end + max_draft)], delta)
                return prop, best_ml_r, len(nexts), 1, len(top), [], 0

            top = [c for c in cands if c[0] == best_ml]
            next_counts: dict[int, int] = defaultdict(int)
            newest_end: dict[int, int] = {}
            for _, end, nt in top:
                next_counts[nt] += 1
                if nt not in newest_end:
                    newest_end[nt] = end
            if self.policy == "longest_freq":
                ranked = sorted(next_counts.keys(), key=lambda t: (-next_counts[t], -newest_end[t]))
                best_nxt = ranked[0]
                best_end = newest_end[best_nxt]
                dom_count = next_counts[best_nxt]
            else:
                best_end = top[0][1]
                best_nxt = top[0][2]
                dom_count = next_counts[best_nxt]
                ranked = [best_nxt] + sorted((t for t in next_counts if t != best_nxt), key=lambda t: (-next_counts[t], -newest_end[t]))

            delta = _indent_delta_for(best_end, np_key, nl_key) if np_key else 0
            prop = self._remap_indent(toks[best_end : min(n_base, best_end + max_draft)], delta)
            alt_prop: list[int] = []
            alt_cnt = 0
            if len(ranked) >= 2 and self.tree_enabled:
                alt_nxt = ranked[1]
                alt_cnt = next_counts[alt_nxt]
                if (dom_count + alt_cnt) / max(len(top), 1) >= 0.70:
                    alt_end = newest_end[alt_nxt]
                    alt_delta = _indent_delta_for(alt_end, np_key, nl_key) if np_key else 0
                    alt_prop = self._remap_indent(toks[alt_end : min(n_base, alt_end + max_draft)], alt_delta)
            return prop, best_ml, len(next_counts), dom_count, len(top), alt_prop, alt_cnt

        # 1. Exact 2+ gram lookup via idx2[(t_prev, t_last)]
        positions = self._idx2.get((t_prev, t_last))
        if positions:
            best_ml = 0
            cands: list[tuple[int, int, int]] = []
            max_ext = self.max_extension
            total_len = n_base + ext_len
            scan = positions[-256:] if len(positions) > 256 else positions
            for pos in reversed(scan):
                end = pos + 1
                if end >= n_base:
                    continue
                ml = 2
                limit = min(max_ext, end, total_len)
                while ml < limit:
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
                return _extract_top_and_alt(cands, best_ml)

        # 2. Normalized + indentation-aware 2+ gram lookup via _idx_norm2
        if self.allow_norm and self.tokenizer is not None and self._norm_indexed == n_base:
            extra_list = [int(t) for t in extra]
            cache = self._get_norm_info([t_prev, t_last, *extra_list])
            i_prev = cache.get(t_prev, (0, "", False, 0))
            i_last = cache.get(t_last, (0, "", False, 0))
            n_prev = i_prev[1]
            n_last = i_last[1]
            is_ws_pair = n_prev.startswith("<") and n_last.startswith("<")
            has_ws = n_prev.startswith("<") or n_last.startswith("<")
            if n_prev and n_last and not is_ws_pair and (has_ws or max(i_prev[0], i_last[0]) >= 3):
                posn2 = self._idx_norm2.get((n_prev, n_last))
                if posn2:
                    nkeys = self._norm_keys
                    extra_norms = [cache.get(t, (0, "", False, 0))[1] for t in extra_list]
                    need_norm_min = max(need_min, 3) if has_ws else max(need_min, 2)
                    best_ml = 0
                    cands = []
                    max_ext = self.max_extension
                    scan = posn2[-128:] if len(posn2) > 128 else posn2
                    for pos in reversed(scan):
                        end = pos + 1
                        if end >= n_base:
                            continue
                        ml = 2
                        limit = min(max_ext, end, total_len)
                        while ml < limit:
                            v_idx = total_len - 1 - ml
                            vn = nkeys[v_idx] if v_idx < n_base else extra_norms[v_idx - n_base]
                            if not vn or nkeys[end - 1 - ml] != vn:
                                break
                            ml += 1
                        if ml >= need_norm_min:
                            cands.append((ml, end, toks[end]))
                            if ml > best_ml:
                                best_ml = ml
                            if ml >= max_ext:
                                break
                    if cands:
                        return _extract_top_and_alt(cands, best_ml, np_key=n_prev, nl_key=n_last)

        # 3. Code-identifier / rare-entity 1-token anchor on m1 (ext_len == 1)
        if allow_ml1 and ext_len == 1 and self._ml1_active():
            t = t_last
            cache = self._get_norm_info([t]) if self.tokenizer is not None else {}
            t_len, t_norm, _, _ = cache.get(t, (self.ml1_min_chars, "", True, 0))
            if t_len >= self.ml1_min_chars and self._is_code_identifier(t, cache):
                pos1 = self._idx1.get(t)
                if pos1 and len(pos1) <= self.ml1_max_occ:
                    valid = [p + 1 for p in pos1 if p + 1 < n_base]
                    if valid:
                        nexts = {toks[e] for e in valid}
                        if len(nexts) == 1:
                            e = valid[-1]
                            return toks[e : min(n_base, e + max_draft)], 1, 1, len(valid), len(valid), [], 0

                if self.allow_norm and t_norm:
                    posn = self._idx_norm1.get(t_norm)
                    if posn and len(posn) <= self.ml1_max_occ:
                        valid = [p + 1 for p in posn if p + 1 < n_base]
                        if valid:
                            nexts = {toks[e] for e in valid}
                            if len(nexts) == 1:
                                e = valid[-1]
                                return toks[e : min(n_base, e + max_draft)], 1, 1, len(valid), len(valid), [], 0

        return [], 0, 0, 0, 0, [], 0

    def query_suffix(
        self,
        extra: Sequence[int],
        max_draft: int,
        *,
        min_match: int | None = None,
        allow_ml1: bool = False,
    ) -> tuple[list[int], int, int, int, int]:
        """Match suffix of ``self._tokens + extra`` inside ``self._tokens``."""
        return self.query_candidates(extra, max_draft, min_match=min_match, allow_ml1=allow_ml1)[:5]

    def can_anchor2(self, m1: int) -> bool:
        """Fast O(1) pre-filter: True iff m1 appeared infrequently in history and could start a 2-step n-gram match."""

        if not self.use_anchor2 or not self._tokens:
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
            cap_b = min(self.max_draft, cap_b + 5 * self._copy_streak)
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
        *,
        first_prob: float | None = None,
    ) -> tuple[list[int], dict[str, Any]] | None:
        """Plan an MTP-anchored (0 extra MTP steps) or direct n-gram draft after reading free `m1`."""

        if not self.enabled or room < 2:
            return None

        # Mode: pure direct n-gram ablation (for controlled comparison)
        if self.mode == "direct":
            prop, ml, ndist, dom_c, tot_c = self.query_suffix((), min(self.max_draft, room), allow_ml1=False)
            dom_ratio = dom_c / max(tot_c, 1)
            if len(prop) >= 2 and (ml >= 3 or (ml == 2 and dom_c >= 2 and dom_ratio >= self.ml2_min_dom)):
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
        prop, ml, ndist, dom_c, tot_c, alt_prop, alt_cnt = self.query_candidates(
            (m1,), min(self.max_draft, room - 1), allow_ml1=True
        )
        if not prop:
            return None
        if ml == 1 and first_prob is not None and first_prob < 0.75:
            return None

        p1 = float(first_prob) if first_prob is not None else (float(mtp_rates[0]) if mtp_rates else 0.88)
        # 2-branch prompt/code fork on m1 when two strong n-gram continuations compete (0 extra MTP steps!)
        if self.tree_enabled and alt_prop and room >= 6 and ml >= 2 and ndist in (2, 3):
            if ml >= 3 or (dom_c >= 2 and ((dom_c + alt_cnt) / max(tot_c, 1)) >= self.tree_min_dom):
                b1_k = min(len(prop), 7, room - 3)
                b2_k = min(len(alt_prop), 7, room - 1 - b1_k)
                if b1_k >= 2 and b2_k >= 2:
                    total_hits = max(tot_c, 1)
                    w1 = dom_c / total_hits
                    w2 = alt_cnt / total_hits
                    # Compare 2-branch expected gain vs cost(1 + 1 + b1_k + b2_k)
                    nr = self._ng_rates[min(4, max(1, ml))]
                    e_tree = 1.0 + p1
                    r1 = p1 * w1
                    for j in range(b1_k):
                        r1 *= nr[min(j, len(nr) - 1)]
                        e_tree += r1
                    r2 = p1 * w2
                    for j in range(b2_k):
                        r2 *= nr[min(j, len(nr) - 1)]
                        e_tree += r2
                    tree_cost = round_cost_fn(2 + b1_k + b2_k, 0)
                    if tree_cost > 0.0 and (e_tree / tree_cost) >= mtp_score * self.mtp_margin:
                        drafts = [int(m1), *prop[:b1_k], *alt_prop[:b2_k]]
                        # parent index for each draft token (-1 = pending row; 0 = m1)
                        parents = [-1, *range(0, b1_k), 0, *range(1 + b1_k, 1 + b1_k + b2_k - 1)]
                        b = min(4, max(1, ml))
                        self.anchor1_rounds += 1
                        self.tree_rounds += 1
                        self.proposals += 1
                        self.proposed_tokens += len(drafts)
                        self.hybrid_extra_proposed += b1_k + b2_k
                        return drafts, {"anchor_len": 1, "ml": ml, "bucket": b, "parents": parents}

        if ml == 2:
            if (dom_c / max(tot_c, 1)) < self.ml2_min_dom:
                return None
            if not self._prompt_is_code and dom_c == 1:
                if first_prob is not None and first_prob < 0.75:
                    return None
                if self.tokenizer is not None:
                    info = self._get_norm_info([self._tokens[-1], int(m1)])
                    i0 = info.get(self._tokens[-1], (0, "", False, 0))
                    i1 = info.get(int(m1), (0, "", False, 0))
                    if not (i0[0] >= 6 or i1[0] >= 6 or i0[2] or i1[2]):
                        return None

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
        *,
        first_prob: float | None = None,
    ) -> tuple[list[int], dict[str, Any]] | None:
        """Plan a 2-step MTP-disambiguated n-gram draft `[m1, m2] + ngram(ctx + [m1, m2])`."""

        if not self.enabled or not self.use_anchor2 or room < 3:
            return None
        self.anchor2_probes += 1
        prop, ml, ndist, dom_c, tot_c = self.query_suffix(
            (m1, m2), min(self.max_draft, room - 2), min_match=max(3, self.min_n)
        )
        if not prop:
            return None
        if ml == 2 and (dom_c < 2 or (dom_c / max(tot_c, 1)) < 0.80):
            return None

        p1 = float(first_prob) if first_prob is not None else (float(mtp_rates[0]) if len(mtp_rates) >= 1 else 0.88)
        p2 = float(mtp_rates[1]) if len(mtp_rates) >= 2 else 0.81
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

    def wants_mtp_branch(self, m1: int, room: int) -> bool:
        """Fast check whether (ctx + [m1]) has a strong n-gram candidate worth a Trigger-B fork."""

        if not self.enabled or not self.tree_enabled or room < 6:
            return False
        prop, ml, _, dom_c, tot_c = self.query_suffix(
            (int(m1),), min(self.max_draft, room - 3), min_match=2, allow_ml1=False
        )
        if len(prop) < 3:
            return False
        if ml == 2 and (dom_c < 2 or (dom_c / max(tot_c, 1)) < self.tree_min_dom):
            return False
        return True

    def wants_mtp_tree(self, m1: int, m2: int, room: int) -> bool:
        """Fast check whether (ctx + [m1]) has a strong alternative continuation diverging from `m2`."""

        if not self.enabled or not self.tree_enabled or room < 6:
            return False
        prop, ml, _, dom_c, tot_c = self.query_suffix(
            (int(m1),), min(self.max_draft, room - 3), min_match=2, allow_ml1=False
        )
        if len(prop) < 3 or int(prop[0]) == int(m2):
            return False
        if ml == 2 and (dom_c < 2 or (dom_c / max(tot_c, 1)) < self.tree_min_dom):
            return False
        return True

    def plan_mtp_ngram_tree(
        self,
        m1: int,
        mtp_list: Sequence[int],
        mtp_rates: Sequence[float],
        room: int,
        mtp_score: float,
        round_cost_fn: Callable[[int, int], float],
        *,
        first_prob: float | None = None,
    ) -> tuple[list[int], dict[str, Any]] | None:
        """Trigger B: fork `[m1, m2..m_d1]` (Branch 1 MTP) and `[prop..]` (Branch 2 n-gram) at `m1`."""

        if not self.enabled or not self.tree_enabled or room < 6 or len(mtp_list) < 3:
            return None
        m2 = int(mtp_list[1])
        prop, ml, ndist, dom_c, tot_c = self.query_suffix(
            (int(m1),), min(self.max_draft, room - 3), min_match=2, allow_ml1=False
        )
        if len(prop) < 3 or int(prop[0]) == m2:
            return None
        if ml == 2 and (dom_c < 2 or (dom_c / max(tot_c, 1)) < self.tree_min_dom):
            return None

        p1 = float(first_prob) if first_prob is not None else (float(mtp_rates[0]) if len(mtp_rates) >= 1 else 0.88)
        p_m2 = float(mtp_rates[1]) if len(mtp_rates) >= 2 else 0.81
        b = min(4, max(2, ml))
        nr = self._ng_rates[b]
        w_match = (dom_c / max(tot_c, 1)) * (0.85 if ml >= 3 else 0.70)
        b2_root_prob = p1 * max(0.0, 1.0 - p_m2) * w_match

        best_pair: tuple[int, int] | None = None
        best_sc = -1.0
        max_k1 = min(len(mtp_list), room - 2)
        for k1 in range(3, max_k1 + 1):
            max_k2 = min(len(prop), 6, room - k1)
            if max_k2 < 2:
                continue
            e_b1 = 1.0 + p1
            r1 = p1
            for j in range(1, k1):
                rj = float(mtp_rates[j]) if j < len(mtp_rates) else float(mtp_rates[-1])
                r1 *= rj
                e_b1 += r1
            r2 = b2_root_prob
            e_b2 = 0.0
            for j in range(1, max_k2 + 1):
                pk = nr[min(j - 1, len(nr) - 1)]
                if b == 2 and ndist > 1:
                    pk *= 0.85
                r2 *= pk
                e_b2 += r2
                tree_cost = round_cost_fn(1 + k1 + j, max(0, k1 - 1))
                if tree_cost > 0.0:
                    sc = (e_b1 + e_b2) / tree_cost
                    if sc > best_sc:
                        best_sc = sc
                        best_pair = (k1, j)

        if best_pair is None or (self.cost_gate and best_sc < mtp_score * self.mtp_margin):
            return None
        d_b1, b2_k = best_pair
        drafts = [*[int(t) for t in mtp_list[:d_b1]], *[int(t) for t in prop[:b2_k]]]
        parents = [-1, *range(0, d_b1 - 1), 0, *range(d_b1, d_b1 + b2_k - 1)]
        self.anchor1_rounds += 1
        self.tree_rounds += 1
        self.proposals += 1
        self.proposed_tokens += len(drafts)
        self.hybrid_extra_proposed += b2_k
        return drafts, {
            "anchor_len": d_b1,
            "b2_len": b2_k,
            "ml": ml,
            "bucket": b,
            "parents": parents,
            "mtp_tree": True,
        }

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
            "tree_rounds": self.tree_rounds,
            "direct_rounds": self.direct_rounds,
            "hybrid_extra_proposed": self.hybrid_extra_proposed,
            "hybrid_extra_accepted": self.hybrid_extra_accepted,
        }


__all__ = ["HybridNGramProposer"]
