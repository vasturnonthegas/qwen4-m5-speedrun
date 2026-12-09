"""Size draft windows and shared rounds from per-depth acceptance, node landing probabilities, and round costs."""

from __future__ import annotations

import os
from typing import Any


def extend_costs(costs: dict[int, float], rows: int) -> dict[int, float]:
    """Interpolate forward costs between known widths and extrapolate wider rounds at the widest known cost per row."""

    if not costs:
        return {}
    measured = sorted(costs)
    widest = measured[-1]
    out: dict[int, float] = {}
    for total in range(1, int(rows) + 1):
        if total in costs:
            out[total] = costs[total]
        elif total > widest:
            out[total] = costs[widest] * total / widest
        else:
            above = next(w for w in measured if w > total)
            below = max((w for w in measured if w < total), default=None)
            out[total] = costs[above] if below is None else (
                costs[below] + (costs[above] - costs[below]) * (total - below) / (above - below))
    return out


class DraftDepth:
    """Draft depth and row allocation for ``FamilyRounds``."""

    # per-depth acceptance: the prior, the weight of the newest round, and rounds between probes one deeper
    depth_prior = (0.85, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5)
    depth_rate = 0.15
    depth_probe_every = 8
    # a round's wall time by depth: measured rounds replace the load-time estimate at this rate
    cost_rate = 0.2

    def _depth_rates(self, stream: Any) -> list[float]:
        state = self._depth_state.get(stream.stream_id)
        if state is None:
            prior = self._active_depth_prior()
            state = {"p": [float(p) for p in prior[:max(1, self.most_drafts)]], "rounds": 0}
            self._depth_state[stream.stream_id] = state
        return state["p"]

    def _active_depth_prior(self) -> tuple[float, ...]:
        if (getattr(self, "_r10_cal_prior", False)
                and not getattr(self.model, "draft_prior", None)
                and not getattr(self, "_custom_prior_set", False)
                and getattr(self.model, "_depth_mode", "stock") != "p0_ema"):
            return (0.88, 0.81, 0.77, 0.76, 0.74, 0.71, 0.68, 0.65, 0.62, 0.60, 0.58, 0.55, 0.52, 0.50, 0.48)
        return self.depth_prior

    def _observe_depth(self, stream: Any, proposed: int, accepted: int) -> None:
        """Draft j was tried when drafts 1 .. j - 1 were kept; its estimate moves toward whether it was kept."""

        rates = self._depth_rates(stream)
        for j in range(min(proposed, len(rates))):
            if accepted < j:
                break
            rates[j] += self.depth_rate * ((1.0 if accepted > j else 0.0) - rates[j])

    def _observe_cost(self, drafts: int, ms: float, *, initializing: bool = False) -> None:
        # a stream's first round carries the prefill-to-decode switch: its time stays in round_stats, not the costs
        if drafts <= 0 or initializing:
            return
        before = self._round_ms.get(drafts)
        self._round_ms[drafts] = ms if before is None else before + self.cost_rate * (ms - before)

    def _observe_r10_overhead(self, rows: int, extra_mtp_steps: int, ms: float, *, initializing: bool = False) -> None:
        """Track residual round overhead (speculate + sync + server) above measured family_costs[rows]."""
        if initializing or rows < 1:
            return
        fwd = self.family_costs.get(rows)
        if fwd is None:
            return
        chain_ms = max(0, int(extra_mtp_steps)) * self._r10_chain_step_ms()
        resid = max(0.0, ms - fwd - chain_ms)
        resid = max(1.0, min(resid, 10.0))
        prev = getattr(self, "_r10_spec_overhead_ms", None)
        self._r10_spec_overhead_ms = resid if prev is None else prev + 0.2 * (resid - prev)

    def _r10_chain_step_ms(self) -> float:
        # Queued batched async chain steps overlap with dispatch (~0.72x of capped sync _time_mtp_step).
        if self.mtp_step_ms > 0.0:
            return min(self.mtp_step_ms, 1.10) * 0.72
        return 0.72

    def _est_round_ms(self, rows: int, extra_mtp_steps: int) -> float:
        """Estimated wall ms of a round verifying ``rows`` tokens and chaining ``extra_mtp_steps`` MTP steps."""
        rows = max(1, min(self.family_width, int(rows)))
        fwd = self.family_costs.get(rows)
        if fwd is None:
            if self.family_costs:
                widest = max(self.family_costs)
                fwd = self.family_costs[widest] * rows / widest
            else:
                fwd = 6.0 + 0.9 * (rows - 1)
        overhead = getattr(self, "_r10_spec_overhead_ms", 1.5)
        return fwd + overhead + max(0, int(extra_mtp_steps)) * self._r10_chain_step_ms()

    def _round_cost(self, drafts: int) -> float | None:
        """Use round wall time when available, else the load-time forward cost plus head steps."""

        if getattr(self, "_r10_cal_prior", False) and self.family_costs:
            # d=1 uses free m1 from speculate (0 extra chain steps); d>=2 pays (d-1) extra chain steps
            return self._est_round_ms(drafts + 1, max(0, drafts - 1))
        if drafts in self._round_ms:
            return self._round_ms[drafts]
        forward = self.family_costs.get(drafts + 1)
        if forward is None:
            return None
        if getattr(self.model, "_depth_mode", "stock") == "p0_ema":
            spec_ms = float(getattr(self, "_spec_overhead_ms", 1.2))
            chain_ms = float(getattr(self, "_chain_step_ms", 1.5))
            return forward + spec_ms + chain_ms * max(0, drafts - 1)
        return forward + self.mtp_step_ms * drafts

    def _depth_and_score(self, stream: Any, *, first_prob: float | None = None) -> tuple[int, float]:
        """Return (chosen_mtp_depth, best_expected_tok_per_ms) combining R09 p0 gating and R10 hybrid scoring."""

        most = min(self.most_drafts, max(1, stream.draft_room - 1))
        if most <= 0:
            return 0, 0.0
        mode = getattr(self.model, "_depth_mode", "stock")
        rates = self._depth_rates(stream)
        if mode in ("fixed", "conf_gate", "conf_cum"):
            cost1 = self._round_cost(1) or 9.0
            p0 = first_prob if first_prob is not None else rates[0]
            return most, (1.0 + p0) / cost1
        if mode == "p0_step":
            cost1 = self._round_cost(1) or 9.0
            if first_prob is None:
                return min(most, 2), (1.0 + rates[0]) / cost1
            p0_t2 = float(getattr(self.model, "_conf_p0", 0.92))
            p0_t3 = float(getattr(self.model, "_conf_tau", 0.995))
            if first_prob < p0_t2:
                return 1, (1.0 + first_prob) / cost1
            if most >= 3 and first_prob >= p0_t3:
                return 3, (1.0 + first_prob + first_prob * rates[1]) / (self._round_cost(3) or (cost1 + 2.0))
            return min(most, 2), (1.0 + first_prob + first_prob * rates[1]) / (self._round_cost(2) or (cost1 + 1.0))
        if mode in ("p0_gate", "p0_ema") and first_prob is not None:
            p0_cut = float(getattr(self.model, "_conf_p0", 0.70 if mode == "p0_ema" else 0.50))
            if first_prob < p0_cut:
                cost1 = self._round_cost(1) or 9.0
                return 1, (1.0 + float(first_prob)) / cost1
        eff_most = most
        if mode == "r16_adaptive":
            q2 = rates[0] * (rates[1] if len(rates) > 1 else rates[0])
            if first_prob is not None:
                p_g0 = float(os.environ.get("TF_MTP_GEAR0_P", "0.45"))
                p_g1 = float(os.environ.get("TF_MTP_GEAR1_P", "0.72"))
                p_g2 = float(os.environ.get("TF_MTP_GEAR2_P", "0.90"))
                q2_g2 = float(os.environ.get("TF_MTP_GEAR2_Q2", "0.60"))
                g3_cap = int(os.environ.get("TF_MTP_GEAR3_MAX", "8"))
                if first_prob < p_g0:
                    cost1 = self._round_cost(1) or 9.0
                    return 1, (1.0 + float(first_prob)) / cost1
                if first_prob < p_g1:
                    eff_most = min(most, 3)
                elif first_prob < p_g2 or q2 < q2_g2:
                    eff_most = min(most, 6)
                else:
                    eff_most = min(most, g3_cap)
            else:
                eff_most = min(most, 6 if q2 >= 0.60 else 4)
        if not self.family_costs:
            rate = first_prob if (mode in ("p0_gate", "p0_ema", "r16_adaptive") and first_prob is not None) else rates[0]
            d = max(1, min(eff_most, 1 if rate < 0.75 else 3 if rate < 0.88 else 5))
            return d, (1.0 + rate) / 11.0
        best, best_rate = 1, -1.0
        expected = run = 1.0
        for d in range(1, eff_most + 1):
            cost = self._round_cost(d)
            if cost is None:
                break
            if d == 1 and mode in ("p0_gate", "p0_ema", "r16_adaptive") and first_prob is not None:
                p_d = float(first_prob)
            else:
                base_p = rates[d - 1] if d - 1 < len(rates) else rates[-1]
                if mode == "r16_adaptive" and first_prob is not None and first_prob >= 0.92:
                    p_d = max(base_p, 0.65 * base_p + 0.35 * min(0.92, float(first_prob)))
                else:
                    p_d = base_p
            run *= p_d
            expected += run
            if expected / cost > best_rate:
                best, best_rate = d, expected / cost
        state = self._depth_state[stream.stream_id]
        state["rounds"] += 1
        probe_every = int(getattr(self, "_probe_every",
                                  getattr(self, "_r10_probe_every", self.depth_probe_every)))
        chosen = best
        if chosen < eff_most and probe_every > 0 and state["rounds"] % probe_every == 0:
            if mode == "r16_adaptive":
                if first_prob is None or first_prob >= 0.85:
                    chosen += 1
            elif mode == "p0_ema":
                if first_prob is not None and first_prob >= 0.90:
                    chosen += 1
            elif not (mode == "p0_gate" and first_prob is not None and first_prob < 0.70):
                chosen += 1
        return chosen, best_rate

    def _depth(self, stream: Any, *, first_prob: float | None = None) -> int:
        """Choose the most expected tokens per unit cost and periodically probe one depth farther to refresh acceptance estimates."""

        return self._depth_and_score(stream, first_prob=first_prob)[0]

    copy_rate = 0.94                   # a copied token lands this often (8+ matching tokens behind it)
    draft_slack = 2                    # drafts a stream offers past what its last shared round granted it

    def _allocate(self, plans: list[list[Any]]) -> None:
        """Trim draft prefixes by landing probability to the shared width with the most expected tokens per unit cost."""

        import mlx.core as mx

        from tensorfold.engine.allocate import allocate, chain_probabilities
        from tensorfold.engine.lane_engine import sanitize_tree

        fixed, probs = [], []
        for stream, cache, _, kind, drafts, forced, parents in plans:
            n = int(drafts.shape[0]) if isinstance(drafts, mx.array) else len(drafts)
            if kind == "forced" or not n:
                fixed.append(1 + (n if kind == "forced" else 0))
                probs.append([])
            elif kind == "copy":
                fixed.append(1)
                probs.append(chain_probabilities([self.copy_rate], n))
            else:
                fixed.append(1)
                probs.append(self._node_chances(stream, cache, n))
        counts = allocate(fixed, probs, self.shared_costs, self._overhead(len(plans)),
                          max(len(plans), int(self.batch_rows)))
        for plan, chances, count in zip(plans, probs, counts):
            if plan[3] == "head":
                self._granted[plan[0].stream_id] = count
            if not chances or count == len(chances):
                continue
            if count == 0:
                plan[3], plan[4], plan[6] = "none", [], None
            elif plan[6] is not None:
                plan[4], plan[6] = sanitize_tree(plan[4], plan[6], count)
            else:
                plan[4] = plan[4][:count]

    def _node_chances(self, stream: Any, cache: list[Any], count: int) -> list[float]:
        """Use model node probabilities or derive chain probabilities from per-depth acceptance."""

        from tensorfold.engine.allocate import chain_probabilities

        if self.node_probabilities:
            chances = self.model.draft_probabilities(cache)
            if chances is not None and len(chances) >= count:
                return [float(p) for p in chances[:count]]
        return chain_probabilities(self._depth_rates(stream), count)

    def _draft_budgets(self, streams: list[Any]) -> list[int]:
        """Budget all nodes for heads providing probabilities; otherwise allocate from per-depth acceptance."""

        from tensorfold.engine.allocate import allocate, chain_probabilities

        if self.node_probabilities:
            # a stream drafts a little past what its last shared round granted it (the lattice's block follows)
            return [self._head_depth(s, min(self._head_depth(s), self._granted.get(s.stream_id, self.most_drafts)
                                            + self.draft_slack)) for s in streams]
        most = [min(self.most_drafts, max(1, s.draft_room - 1)) for s in streams]
        probs = [chain_probabilities(self._depth_rates(s), m) for s, m in zip(streams, most)]
        counts = allocate([1] * len(streams), probs, self.shared_costs, self._overhead(len(streams)),
                          max(len(streams), int(self.batch_rows)))
        return [self._head_depth(s, min(m, max(1, c))) for s, m, c in zip(streams, most, counts)]

    def _overhead(self, streams: int) -> float:
        """A shared round's milliseconds beyond its forward at this many streams (nearest measured count)."""

        if not self._overhead_ms:
            return 8.0
        nearest = min(self._overhead_ms, key=lambda n: abs(n - streams))
        return self._overhead_ms[nearest]

    def _observe_overhead(self, streams: int, rows: int, ms: float) -> None:
        forward = self.shared_costs.get(rows)
        if forward is None:
            return
        extra = max(0.0, ms - forward)
        before = self._overhead_ms.get(streams)
        self._overhead_ms[streams] = extra if before is None else before + 0.2 * (extra - before)
