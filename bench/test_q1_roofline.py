#!/usr/bin/env python3
"""CPU-only unit tests for Q1 benchmark helpers, active-bytes audit, and roofline math (no GPU lock needed)."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import roofline_profiler as rp  # noqa: E402
import run_bench as rb  # noqa: E402


class TestQ1RooflineCPU(unittest.TestCase):
    MODEL_DIR = rp.DEFAULT_MODEL_DIR

    def test_checkpoint_byte_audit_exact(self) -> None:
        if not self.MODEL_DIR.exists():
            self.skipTest(f"Cached model snapshot not present: {self.MODEL_DIR}")
        ckpt = rp.inspect_checkpoint_tensors(self.MODEL_DIR)
        self.assertEqual(ckpt["total_bytes"], 28_868_837_656)
        self.assertEqual(ckpt["num_layers"], 40)
        self.assertEqual(ckpt["num_gdn_layers"], 30)
        self.assertEqual(ckpt["num_qsa_layers"], 10)
        self.assertEqual(ckpt["num_experts"], 256)
        self.assertEqual(ckpt["single_expert_bytes"], 1_966_080)
        # Sum of classified tensor groups equals total_bytes
        self.assertEqual(sum(ckpt["by_group_bytes"].values()), ckpt["total_bytes"])
        self.assertEqual(ckpt["by_group_bytes"]["ple_table"], 6_400_143_640)
        self.assertEqual(ckpt["by_group_bytes"]["moe_routed"], 20_132_659_200)

    def test_stage_active_bytes_and_topk_monotonicity(self) -> None:
        if not self.MODEL_DIR.exists():
            self.skipTest(f"Cached model snapshot not present: {self.MODEL_DIR}")
        ckpt = rp.inspect_checkpoint_tensors(self.MODEL_DIR)
        ab_k8 = rp.stage_active_bytes(ckpt, top_k=8, rows=1, context_len=128)
        ab_k7 = rp.stage_active_bytes(ckpt, top_k=7, rows=1, context_len=128)
        ab_k6 = rp.stage_active_bytes(ckpt, top_k=6, rows=1, context_len=128)
        # Dropping 1 routed expert across 40 layers saves exactly 40 * 1,966,080 = 78,643,200 bytes
        self.assertAlmostEqual(ab_k8["moe_40x"] - ab_k7["moe_40x"], 40 * 1_966_080, delta=1)
        self.assertAlmostEqual(ab_k7["moe_40x"] - ab_k6["moe_40x"], 40 * 1_966_080, delta=1)
        # 4K context QSA reads more KV & pooled blocks than 128-token context
        ab_128 = rp.stage_active_bytes(ckpt, top_k=7, rows=1, context_len=128)
        ab_4k = rp.stage_active_bytes(ckpt, top_k=7, rows=1, context_len=4096)
        self.assertGreater(ab_4k["qsa_10x"], ab_128["qsa_10x"] + 30e6)
        # LM head R15 2-bit rerank is ~127.76 MB vs 317.85 MB stock 4-bit
        self.assertAlmostEqual(ab_k7["lm_head"] / 1e6, 127.76, places=1)
        ab_stock_lm = rp.stage_active_bytes(ckpt, top_k=7, rows=1, lmhead_mode="stock")
        self.assertAlmostEqual(ab_stock_lm["lm_head"] / 1e6, 317.85, places=1)

    def test_roofline_metrics_and_ranking(self) -> None:
        m1 = rp.compute_roofline_metrics("moe_40x_k7", 506.5e6, 2.0, ref_dram_gbs=506.5, live_dram_gbs=500.0)
        self.assertAlmostEqual(m1["roofline_506_ms"], 1.0, places=3)
        self.assertAlmostEqual(m1["achieved_gb_s"], 253.25, places=2)
        self.assertAlmostEqual(m1["util_506_pct"], 50.0, places=1)
        self.assertAlmostEqual(m1["excess_506_ms"], 1.0, places=3)

        m2 = rp.compute_roofline_metrics("host_dispatch", 0.0, 0.4, ref_dram_gbs=506.5)
        self.assertEqual(m2["roofline_506_ms"], 0.0)
        self.assertAlmostEqual(m2["excess_506_ms"], 0.4, places=3)

        ranked = rp.rank_bottlenecks([m2, m1])
        self.assertEqual(ranked[0]["stage"], "moe_40x_k7")
        self.assertEqual(ranked[0]["rank"], 1)
        self.assertEqual(ranked[1]["rank"], 2)
        self.assertAlmostEqual(sum(r["pct_of_total_ms"] for r in ranked), 100.0, places=0)
        self.assertAlmostEqual(sum(r["pct_of_excess_ms"] for r in ranked), 100.0, places=0)

    def test_expected_unique_experts_bounds(self) -> None:
        self.assertEqual(rp.expected_unique_experts(256, 7, 1), 7.0)
        u6 = rp.expected_unique_experts(256, 7, 6)
        self.assertGreater(u6, 7.0)
        self.assertLess(u6, 42.0)

    def test_run_bench_eval_suite_contract(self) -> None:
        self.assertEqual(len(rb.SPEED_WORKLOADS), 4)
        self.assertEqual(len(rb.QUALITY_TASKS), 16)
        self.assertEqual(len(rb.PPL_PASSAGES), 8)
        # Smoke check __main__ audit-only CLI output
        out = rp.inspect_checkpoint_tensors(self.MODEL_DIR) if self.MODEL_DIR.exists() else {}
        if out:
            encoded = json.dumps(out)
            self.assertIn("ple_table", encoded)


if __name__ == "__main__":
    unittest.main(verbosity=2)
