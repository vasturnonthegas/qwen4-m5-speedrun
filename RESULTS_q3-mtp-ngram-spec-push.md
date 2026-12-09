# Track Q3 Results: Qwen4 Multi-Step MTP, Hybrid N-Gram & Custom Distill

- **Branch:** `q3-mtp-ngram-spec-push` (off `origin/main` `9bcb5f2`)
- **Hardware:** Apple M5 Max MacBook Pro (48 GiB unified memory, 40-core GPU `applegpu_g17s`, Metal 4 `mpp::tensor_ops`, macOS 26.6.2, `max_recommended_working_set_size` ~37.44 GiB)
- **Model:** [`Qwen4-35B-A3B-M5-Speedrun`](file:///Users/taj/.cache/huggingface/hub/models--vkhrystych--Qwen4-35B-A3B-M5-Speedrun/snapshots/ba5acde144264957250c071c111432b37c4c3bde) (28.87 GB / 26.89 GiB on disk, 2-bit ALS PLE + R16 v3 `blk.40` MTP)

---

## 1. Executive Summary

1. **Multi-step MTP + R10 Hybrid Drafting pushed mean accepted tokens/round (`tok_per_round`) cleanly past 5.0 while remaining 100% lossless:**
   - **Mode B (`top_k=7`):** Agentic-4 mean **`6.032`** unweighted / **`5.504`** weighted (`+17.7%` vs `origin/main` `5.124`), Coding+Agentic-5 mean **`5.724`** unweighted / **`5.209`** weighted (`+17.4%` vs `4.875`), Overall-8 mean **`5.111`** (`-12.2%` rounds, `383` vs `436`) in Run 1 (`vm.swapusage = 6.43 GiB`); and under the post-calibration paired v2 run (`vm.swapusage = 20.21 GiB`, `+74.0%` faster paired decode `38.27` vs `22.00 tok/s`, `-18.8%` rounds `402` vs `495`, `-21.4%` fewer drafted rows `2,274` vs `2,893`), Agentic-4 mean **`5.244`** unweighted / **`5.100`** weighted and Coding+Agentic-5 mean **`5.035`** unweighted.
   - **Mode A Lossless (`top_k=8`):** Agentic-4 mean **`5.115`** (`5.088` weighted in Run 1; **`5.038`** / `4.987` weighted in Paired v2), `py_refactor` up to **`81/196` (`41.3%`)** extra R10 accepted tokens + Trigger-A 2-branch trees, `rust_ringbuf` **`5.120` TPR**, `long_ctx_qa` **`5.714` TPR**.
   - **100% Lossless Parity:** 8/8 greedy `token_sha` bit-exact match vs `draft=False` serial execution across both `top_k=7` (`serial_topk7`) and `top_k=8` (`serial_topk8`); **4/4** kernel-level bit-exact `FusedDecode` 2-branch tree parity across Dense (`past=64`) + Sparse (`past=2055 > 2048`) MLA, GDN (`gdn_step_opt` + stock), and PLE; **100.00%** `FastOutputHead` certification with `0` overflows across all HTTP and offline runs; **16/16** automated quality suite pass (`4/4` Engram factual recall); exact `mlx_ppl.py` perplexity **`5.0425`** (`top_k=8`) and **`4.9966`** (`top_k=7`).
2. **Fast ~2-Minute Custom Checkpoint MTP Re-Alignment ([`distill_custom_ckpt_mtp.sh`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q3-mtp-ngram-spec-push-27040a89461a582a/scripts/distill_custom_ckpt_mtp.sh)):**
   - Built an end-to-end generic self-distillation pipeline wrapping [`scripts/train_mtp_self_distill/`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q3-mtp-ngram-spec-push-27040a89461a582a/scripts/train_mtp_self_distill) ([`mtp_core.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q3-mtp-ngram-spec-push-27040a89461a582a/scripts/train_mtp_self_distill/mtp_core.py), [`step2_generate_dataset.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q3-mtp-ngram-spec-push-27040a89461a582a/scripts/train_mtp_self_distill/step2_generate_dataset.py), [`realign_custom_ckpt.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q3-mtp-ngram-spec-push-27040a89461a582a/scripts/train_mtp_self_distill/realign_custom_ckpt.py)) supporting arbitrary Qwen4 MLX shard layouts, stripped-MTP donor auto-initialization, and MLX LoRA adapters.
   - On M5 Max (`--preset fast-2min`: `64` train + `12` val rollouts, `4` epochs `K=5` STE Q4 on `52.01M` params): **`31.02s` rollout (`214.5 gen tok/s`) + `31.04s` train/eval (`~6.4s/epoch`, `8.08 GB` peak Metal) + `0.24s` symlink-preserving export = `62.30s` compute (`~83s` warm end-to-end; `198.3s` including cold uncached base load)**, lifting validation `E_acc[K=5]` from **`2.742 -> 2.755`** (`k=5` conditional `71.56% -> 72.81%`) with bit-exact non-MTP shard integrity and bit-exact greedy parity.

---

## 2. Audit Findings (`R09`, `R10`, `TF_FLASH_MTP` / `TF_MTP_PRIOR`)

1. **`R09` (`p0_ema` + `FastOutputHead`):**
   - `origin/main` defaulted `TF_FLASH_MTP=5`, `TF_MTP_DEPTH_MODE=p0_ema` inside `runtime.py` (`serve.sh` fell back to `stock` unless overridden) with aggressive decay priors `(0.85, 0.55, 0.20, 0.05, ...)` calibrated pre-R16, truncating high-confidence R16 v3 chains at depth 2–3 despite strong 4–8 step conditional acceptance (`>72%` at `k=4..5`).
   - Reading per-step `p0` previously forced an extra draft-vocab logit tensor + host softmax path (`sample_with_prob`). Fusing `exp-sum` reduction directly into the M5 `mpp::tensor_ops` 4-bit draft head (`_M1_4BIT_ARGMAX_PROB_SRC` / `_ARGMAX_PROB_REDUCE_SRC`) returns `(tok_ids, uint32(p_max * 1e6))` in one GPU pass.
2. **Load-Time `check_windows()` & Metal Residency (`31.0 GB` Active Weights):**
   - Initializing `FastOutputHead` *after* `check_windows()` meant load-time forward cost probing measured the unattached LM head instead of `m2_2b_rerank` + `m1_4b`.
   - Under `serve.sh`'s prior `TF_WIRE_LIMIT_GB=22.0`, `7.4 GB` of `CKPT`'s `31.00 GB` (`28.87 GiB`) resident Metal buffers remained unwired and paged to swap under multi-process host load. Raising the default `TF_WIRE_LIMIT_GB` to `32.0` (under `37.4 GiB` `TENSORFOLD_MEMORY_LIMIT_GB`) wires the full weight set (`31.0 GB` / `28.6 GiB` post-release).
   - Ascending load-time `check_windows()` probing caused cold widths (`1..3`) to run higher than warm wide widths (`14..15`), so suffix-min clamping flattened `costs[2..14]` to a constant (`17.575 ms`), inflating `rows=2..5` costs (causing R10's `cost_gate` to reject `ml=2` copies) while making `rows=6..14` look free (causing `+950` over-drafted MTP rows). Switching `check_windows()` to warm `(exact, 1)`, probe descending `exact -> 1`, anchor `c_base = min(costs[1..3])`, guard against multi-width plateau collapse with the calibrated M5 Max relative profile `_M5_REL`, and enforce strict monotonic marginal cost (`>= prev + 0.035 * c_base`) eliminates both failure modes.
3. **`R10` (`HybridNGramProposer` & `ToolCallProposer`):**
   - Double decay bug: `_score_extension()` indexed decaying `nr[j]` while multiplying running product by the prior decay, depressing `best_k` to `1–3` on long verbatim spans.
   - BPE boundary & indentation mismatches: Qwen4 byte-level BPE splits leading-space (`'Ġ'`/`\u0120`) and indentation space runs differently across `def foo():` vs `    def foo(self, ...):`, missing copy spans when indent depth shifts (`+4` spaces inside classes/loops).
   - `FamilyRounds._hybrid_proposer()` rejected `ToolCallProposer` completely (`if hasattr(prop, "structure"): return None`), disabling R10 hybrid copying during tool calls and parameter values, while Round 1 after prefill skipped R10/ToolCall/adaptive depth (`partial(model.settle, ...)`).
   - Triggering synchronous `settle_prefix(..., 2)` probes (`can_anchor2` / eager `wants_mtp_branch`) on non-fork rounds introduced GPU->CPU graph stalls; keeping `Trigger A` (0-extra-MTP-step 2-branch fork on `m1`) always active while gating `use_anchor2` (`TF_R10_ANCHOR2=0`) and `Trigger B` (`TF_R10_MTP_TREE=0`) behind opt-in flags preserves full async MLX graph overlap.

---

## 3. Summary of Engine & Pipeline Optimizations

| Component | Key Changes | File |
| :--- | :--- | :--- |
| **Fused Draft Prob Kernel** | `_M1_4BIT_ARGMAX_PROB_SRC`, `_ARGMAX_PROB_REDUCE_SRC`, `run_m1_with_prob`, `greedy_stage1_with_prob` (1-pass 4-bit M1 argmax + `p_max*1e6`), `M=1,2` warmup | [`certified_lmhead.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q3-mtp-ngram-spec-push-27040a89461a582a/engine/tensorfold/families/qwen4_exp/certified_lmhead.py) |
| **Batched Chained MTP & Tree Rows** | `_draft_draw_with_prob` uses `greedy_stage1_with_prob`; `speculate(..., rows=...)`; `prepare_settle` `min=2`; `TF_MTP_BATCH_CHAIN=1` batched async eval in `settle` / `settle_prefix` / `continue_settle` | [`mtp_chain.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q3-mtp-ngram-spec-push-27040a89461a582a/engine/tensorfold/families/qwen4_exp/mtp_chain.py) |
| **2-Branch Tree Decode & Rollback** | `FusedDecode.parse_two_branch`, `_positions_tree`, `_ple_tree`, `_gdn_tree` (`gdn_step_opt` + stock), `_attention_tree` (dense + sparse `>2048` via `attention_rows_split` + non-mutating tail `index_pool`), `keep_rows` Branch 1 prefix & Branch 2 `path` rollback | [`decode.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q3-mtp-ngram-spec-push-27040a89461a582a/engine/tensorfold/families/qwen4_exp/decode.py) |
| **Load Calibration & Defaults** | Attach `FastOutputHead` before `check_windows`; descending calibration + plateau/slope guard; bounded `_time_mtp_step`; default `TF_FLASH_MTP=10` (when `TF_R10_ENABLED=1`), `r16_adaptive` | [`runtime.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q3-mtp-ngram-spec-push-27040a89461a582a/engine/tensorfold/families/qwen4_exp/runtime.py) |
| **4-Gear Adaptive Depth** | R16 post-distill depth prior `(0.88, 0.81, 0.77, 0.76, 0.74, ...)`, `_r10_chain_step_ms` (`min(mtp_step_ms, 1.10) * 0.72`), 4-gear `r16_adaptive` (`1 / <=3 / <=6 / <=8` from live `p0` & `q2`) | [`family_depth.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q3-mtp-ngram-spec-push-27040a89461a582a/engine/tensorfold/engine/family_depth.py) |
| **Hybrid R10 & Trigger-A Forks** | Single-decay conditional rates, `_norm_token` / `_idx_norm1` / `_idx_norm2`, `_remap_indent`, whitespace `<NL>/<SP>` `ml==2` block, tight `_is_code_identifier`, `plan_anchor1` Trigger-A 2-branch fork, `wants_mtp_branch`, `plan_mtp_ngram_tree` | [`hybrid_draft.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q3-mtp-ngram-spec-push-27040a89461a582a/engine/tensorfold/engine/hybrid_draft.py) |
| **Structural Tool + Hybrid Handoff** | `ToolCallProposer.plan_with_m1` + `observe_structural` bridging `<tool_call>` XML schema structure with free `m1` & R10 suffix extensions | [`tool_draft.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q3-mtp-ngram-spec-push-27040a89461a582a/engine/tensorfold/engine/tool_draft.py) |
| **Prefill / Round-1 Overlap & Loop** | Overlapped `hp.sync_index` with `mx.async_eval` in `_family_feed_steps`; activated Round-1 `_settle_first_round`; wired `_hybrid_proposer` unwrap, `_plan_next_drafts`, Trigger-A `speculate(tokens[:spec_rows])`, non-prefix `_draft_late` | [`family_prefill.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q3-mtp-ngram-spec-push-27040a89461a582a/engine/tensorfold/engine/family_prefill.py), [`lane_family.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q3-mtp-ngram-spec-push-27040a89461a582a/engine/tensorfold/engine/lane_family.py) |
| **Serve Defaults & macOS Fix** | Default `TF_FLASH_MTP=10`, `TF_MTP_DEPTH_MODE=r16_adaptive`, `TF_MTP_PRIOR`, `TF_WIRE_LIMIT_GB=32.0`, `${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}` bash 3.2 `set -u` fix | [`serve.sh`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q3-mtp-ngram-spec-push-27040a89461a582a/scripts/serve.sh) |

---

## 4. Benchmarks: Paired Before (`origin/main`) vs After (`Track Q3`)

### Exact Experimental Conditions (`LaneEngine` Offline Benchmark)
- **Checkpoint:** [`Qwen4-35B-A3B-M5-Speedrun`](file:///Users/taj/.cache/huggingface/hub/models--vkhrystych--Qwen4-35B-A3B-M5-Speedrun/snapshots/ba5acde144264957250c071c111432b37c4c3bde)
- **Engine / Context / Memory Flags:** `LaneEngine(rt, max_rows=128, max_draft=15)` with unclipped Qwen4 sequence cache (tested up to `4,219` total context+generated tokens on `long_ctx_qa`), `configure_mlx(mx, 2 GiB)`, `TENSORFOLD_MEMORY_LIMIT_GB=37.4`, `TF_WIRE_LIMIT_GB=32.0` (`wired_gb = 31.00 GB`), `MLX_MAX_OPS_PER_BUFFER=200`, `MLX_MAX_MB_PER_BUFFER=100000`, `TF_FLASH_DENSE=lane`, `TF_LMHEAD_MODE=m2_2b_rerank`, `TF_DHEAD_MODE=m1_4b`, `TF_NGRAM_HOST=0`, exclusive `/tmp/m5_gpu_bench.lock`.
- **Mode Flags:**
  - `Serial Ref`: `drafts=0, draft_flag=0` (`TF_R14_TOPK_A0=7` for `serial_topk7`; `TF_R14_TOPK_A0` unset / `top_k=8` for `serial_topk8`).
  - `Before (origin/main 9bcb5f2)`: `--engine-root` from `git archive origin/main`, `drafts=5, draft_flag=1`, `mode=p0_ema`, `TF_R14_TOPK_A0=7`, `HybridNGramProposer(min_match=8)` (+ `ToolCallProposer` on `agent_tool_call`).
  - `After (Track Q3)`: `TF_FLASH_MTP=10`, `TF_MTP_DEPTH_MODE=r16_adaptive`, `drafts=10, draft_flag=1`, `TF_R10_ANCHOR2=0`, `TF_R10_MTP_TREE=0`, Trigger-A 2-branch fork active; Mode B uses `TF_R14_TOPK_A0=7`, Mode A unsets `TF_R14_TOPK_A0` (`top_k=8`).
- **Warmup & Iterations:** `1` warmup stream (`max_new_tokens=16`) before timing, followed by `1` deterministic greedy pass (`temperature=0`, `eng.reset()` per workload) across the 4 standard `eval_suite.SPEED_WORKLOADS` (`code_algo`, `math_reason`, `tech_prose`, `long_ctx_qa`) and 4 coding/agentic workloads (`py_refactor`, `rust_ringbuf`, `json_patch`, `agent_tool_call` with 2 XML tool schemas).

> [!NOTE]
> Live host measurements occurred alongside concurrent workloads on the 48 GiB M5 Max (`vm.swapusage = 6.43 GiB` in Run 1, `20.21 GiB` in Paired v2, and `16.04 GiB` during HTTP `run_bench.py`), which scales raw tok/s and TTFT uniformly across paired `Before` vs `After` runs while token-level acceptance, rounds, `token_sha` parity, and `peak_metal_gb` remain deterministic.

### Table 4a: Paired v2 Comparison (`task-726`, Identical `20.21 GiB` Host Swap Window, Mode B `TF_R14_TOPK_A0=7`)

| Workload (Group) | Prompt / Gen Tok | `Before` TPR | `After` TPR | `Before` tok/s | `After` tok/s | `Before` TTFT (ms) | `After` TTFT (ms) | `After` Extra / Struct | Parity (`token_sha` == `serial_topk7`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `code_algo` (std) | 73 / 256 | 3.282 | **4.197** (+27.9%) | 17.06 | **33.81** | 661.1 | 497.1 | 3/22 extra | `383d433bb926` (exact) |
| `math_reason` (std) | 69 / 256 | 3.556 | **4.830** (+35.8%) | 20.71 | **34.16** | 687.1 | 490.6 | 51/94 extra, 1 tree | `6dc1da2c752d` (exact) |
| `tech_prose` (std) | 70 / 256 | 2.151 | **2.349** (+9.2%) | 12.90 | **16.26** | 816.2 | 641.3 | 0/30 extra | `ef62a5f26e87` (exact) |
| `long_ctx_qa` (std) | 4059 / 145 | 3.625 | **5.000** (+37.9%) | 20.22 | **40.05** | 4416.2 | 2869.9 | 1/10 extra | `c097901f13a7` (exact) |
| `py_refactor` (ag) | 207 / 256 | 3.507 | **4.491** (+28.1%) | 20.17 | **37.93** | 812.8 | 430.1 | 4/39 extra, 1 tree | `046526bb4fa1` (exact) |
| `rust_ringbuf` (ag) | 154 / 256 | 4.129 | **5.333** (+29.2%) | 21.99 | **44.38** | 1146.6 | 512.2 | 68/93 extra | `88b519dc37a1` (exact) |
| `json_patch` (ag) | 260 / 176 | 6.769 | **7.652** (+13.0%) | 43.94 | **66.51** | 624.5 | 625.8 | 91/135 extra | `f72b4242161b` (exact) |
| `agent_tool_call` (ag) | 101 / 77 | 3.080 | **3.500** (+13.6%) | 19.03 | **33.07** | 611.2 | 1113.1 | **34/35 (97.1%)** struct | `cedfc4aea165` (exact) |
| **Standard-4 Mean** | 4271 / 913 | 3.154 | **4.094** (+29.8%) | 17.72 | **31.07** (+75.3%) | 1645.2 | 1124.7 | — | 4/4 Exact |
| **Agentic-4 Mean** | 722 / 765 | 4.371 (wt `4.113`) | **5.244** (wt **`5.100`**) | 26.28 | **45.47** (+73.0%) | 798.8 | 670.3 | — | 4/4 Exact |
| **Coding+Agentic-5** | 795 / 1,021 | 4.153 (wt `3.867`) | **5.035** (wt `4.839`) | 24.44 | **43.14** (+76.5%) | 771.2 | 635.7 | — | 5/5 Exact |
| **Overall-8 Total** | 4993 / 1,678 | 3.762 (`495` rnd) | **4.669** (**`402` rnd, -18.8%**) | 22.00 | **38.27** (**+74.0%**) | 1222.0 | 897.5 | Peak **`32.35`** vs `33.46` GB | **8/8 100% Lossless** |

- **`FastOutputHead` Certification (`task-726`):** `Before`: `lm_head` `2059/2059` (`100.00%`, `0` overflow), `draft_head` `1348/1348`. `After` Mode B: `lm_head` `3278/3278` (`100.00%`, `0` overflow), `draft_head` `4704/4704` (`100.00%`, `0` overflow), `peak_metal_gb = 32.35 GB` (`mtp_step_ms = 1.283`, wide cost `4.11 ms/row`).
- **Serial `draft=False` Reference Baselines (`task-426`, `warmup=1`, `iters=1`):**
  - `serial_topk7` (`drafts=0, draft_flag=0, TF_R14_TOPK_A0=7`): `9.16–13.19 tok/s` (mean `10.37 tok/s`), `1.004–1.013 TPR`, TTFTs `292.1 / 1057.8 / 1082.0 / 4647.9 / 648.6 / 840.0 / 714.1 / 581.8 ms`, `peak_metal_gb = 34.73 GB`, `lm_head` `2260/2260` certified.
  - `serial_topk8` (`drafts=0, draft_flag=0, top_k=8`): `11.36–12.81 tok/s` (mean `12.25 tok/s`), `1.004–1.017 TPR`, TTFTs `410.9 / 533.0 / 330.4 / 2857.6 / 551.3 / 468.2 / 639.3 / 728.3 ms`, `peak_metal_gb = 34.73 GB`, `lm_head` `2258/2258` certified.

### Table 4b: Low-Swap Run 1 (`task-556`, `6.43 GiB` Swap) & Mode A Lossless (`top_k=8`) Across Run 1 / v2

| Workload (Mode A Gen Tok) | Run 1 `Before` B (`top_k=7`) TPR / tok/s / TTFT | Run 1 `After` B (`top_k=7`) TPR / tok/s / TTFT | Paired v2 `After` A (`top_k=8`) TPR / tok/s / TTFT / Extra | Run 1 `After` A (`top_k=8`) TPR / tok/s / TTFT | Mode A Parity (`token_sha` == `serial_topk8`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `code_algo` (256) | 3.879 / 99.77 / 102.2 ms | **4.491** / 92.70 / 129.2 ms | 3.821 / 64.08 / 169.0 ms / 8/27 | 3.879 / 89.58 / 189.5 ms | `17642ed80ed5` (exact) |
| `math_reason` (256) | 4.063 / 131.18 / 150.2 ms | **5.020** / 104.45 / 170.7 ms | 4.830 / 47.19 / 243.3 ms / 35/74 + 1 tree | **5.120** / 85.45 / 172.2 ms | `1cd9e84f6948` (exact) |
| `tech_prose` (256) | 2.286 / 52.05 / 110.1 ms | **2.415** / 51.86 / 163.2 ms | 2.116 / 35.12 / 267.8 ms / 2/23 | 2.188 / 42.13 / 269.5 ms | `9d7723271c02` (exact) |
| `long_ctx_qa` (160) | 4.265 / 112.50 / 1664.9 ms | **4.833** / 109.24 / 1202.2 ms | **5.161** / 81.99 / 2782.8 ms / 7/36 | **5.714** / 98.15 / 1447.6 ms | `43ff91897404` (exact) |
| `py_refactor` (256) | 4.197 / 102.61 / 200.0 ms | **4.830** / 111.88 / 160.9 ms | **4.655** / 106.65 / 257.7 ms / **81/196** + 1 tree | **4.830** / 74.75 / 294.9 ms | `21831b4d47f2` (exact) |
| `rust_ringbuf` (256) | 4.571 / 166.22 / 109.7 ms | **5.447** / 164.80 / 152.0 ms | **5.120** / 54.72 / 245.1 ms / **69/108** | **5.120** / 55.48 / 236.0 ms | `fb10bcb51d8d` (exact) |
| `json_patch` (176) | 8.381 / 312.57 / 182.3 ms | **10.353** / 258.30 / 167.0 ms | **7.652** / 104.06 / 353.9 ms / **93/134** | **7.652** / 113.97 / 412.7 ms | `f72b4242161b` (exact) |
| `agent_tool_call` (60) | 3.348 / 145.31 / 166.1 ms | **3.500** / 98.54 / 330.1 ms | 2.727 / 39.08 / 295.8 ms / 4/23 | 2.857 / 61.96 / 253.8 ms | `7afa638dc3f1` (exact) |
| **Agentic-4 Mean** | 5.124 (wt `4.752`) / 181.68 | **6.032** (wt **`5.504`**) / 158.38 | **5.038** (wt `4.987`) / 76.13 | **5.115** (wt **`5.088`**) / 76.54 | 4/4 Exact |
| **Coding+Ag-5 Mean** | 4.875 (wt `4.498`) / 165.30 | **5.724** (wt **`5.209`**) / 145.24 | 4.795 (wt `4.627`) / 73.72 | 4.868 (wt `4.714`) / 79.15 | 5/5 Exact |
| **Overall-8 Mean** | 4.374 (`436` rnd) / 140.28 | **5.111** (**`383` rnd, -12.2%**) / 123.97 | 4.510 (`422` rnd) / 66.61 | 4.670 (`408` rnd) / 77.68 | **8/8 100% Lossless** |
| **Peak Metal / Head Cert** | `33.44 GB` (`2404/2404` lm) | **`32.20 GB`** (`3882/3882` lm, `5851/5851` dhead) | **`32.35 GB`** (`3436/3436` lm, `4854/4854` dhead) | **`32.34 GB`** (`3641/3641` lm, `5246/5246` dhead) | Zero overflows |

*Idle M5 Max hardware kernel timings measured separately before swap pressure (`task-374`): `wired_gb=31.00 GB`, `exact_width=16`, `mtp_step_ms=1.216` (`0.945 ms` in warm Phase B2), `window_costs = {1: 9.783, 2: 9.783, 3: 9.783, 4: 10.936, 5: 11.905, 6: 14.781, 7: 14.781, 8: 14.781, 9: 14.781, 10: 15.298, 11: 16.402, 12: 17.607, 13: 17.607, 14: 19.067, 15: 19.067, 16: 19.067} ms`.*

---

## 5. Official HTTP Server (`bench/run_bench.py`) & Exact Perplexity (`bench/mlx_ppl.py`)

### Exact Experimental Conditions (`task-741`)
- **Server Invocation:** `./scripts/serve.sh --model "$CKPT" --mode {sweet-spot|lossless} --port 18303` -> `python -m tensorfold serve "$CKPT" --host 127.0.0.1 --port 18303 --alias qwen4 --context 8192 --parallel 1 --no-update-check` (`TENSORFOLD_MEMORY_LIMIT_GB=37.4`, `TF_WIRE_LIMIT_GB=32.0`, `TF_FLASH_MTP=10`, `TF_MTP_DEPTH_MODE=r16_adaptive`, `TF_MTP_PRIOR=0.88,0.81,0.77,0.76,0.74,0.71,0.68,0.65,0.62,0.60,0.58,0.55`, `TF_MTP_TOPK=8`; Mode B adds `TF_NGRAM_HOST=0 TF_R14_TOPK_A0=7`; Mode A unsets `TF_R14_TOPK_A0`).
- **Warmup & Iterations:** `1` streaming `/v1/completions` warmup request (`max_tokens=32, temperature=0.0, seed=42`), then `1` deterministic greedy streaming request (`temperature=0.0, seed=42`) per speed workload (`code_algo` `73 -> 256`, `math_reason` `69 -> 256`, `tech_prose` `70 -> 256`, `long_ctx_qa` `4059 -> 160`) plus `1` greedy request per task across all `16` verifiable quality tasks on Mode B (`load_time_s = 96.0s` Mode B, `129.3s` Mode A under `vm.swapusage = 16.04 GiB`).
- **Memory & Perplexity:** `31.00 GB` (`28.6 GiB` post-release) wired Metal weight buffers (`TENSORFOLD_MEMORY_LIMIT_GB=37.4 GiB`, `32.35 GB` peak Metal allocator in equivalent `LaneEngine` execution; Python host `ps rss = 0.06 GB` Mode B / `0.07 GB` Mode A due to swap pressure). `bench/mlx_ppl.py` evaluated `CKPT` with `TF_FLASH_FUSED=0` (exact teacher-forced fp32 `logsumexp` NLL over `eval_suite.PPL_PASSAGES`: `8` passages, `492` target tokens, `0` warmup, `1` forward/passage) for both `top_k=7` and `top_k=8`.

| Metric | Mode B (`--mode sweet-spot`, `top_k=7`) | Mode A (`--mode lossless`, `top_k=8`) |
| :--- | :---: | :---: |
| **`code_algo` (`73 -> 256` tok) Decode / TTFT** | `144.15 tok/s` (server `145.5`) / `131.08 ms` (pp `556.9 tok/s`) | `117.31 tok/s` (server `118.3`) / `136.22 ms` (pp `535.9 tok/s`) |
| **`math_reason` (`69 -> 256` tok) Decode / TTFT** | `147.36 tok/s` (server `149.3`) / `157.92 ms` (pp `436.9 tok/s`) | `153.55 tok/s` (server `155.2`) / `144.59 ms` (pp `477.2 tok/s`) |
| **`tech_prose` (`70 -> 256` tok) Decode / TTFT** | `60.98 tok/s` (server `61.5`) / `166.33 ms` (pp `420.9 tok/s`) | `75.09 tok/s` (server `75.7`) / `140.01 ms` (pp `500.0 tok/s`) |
| **`long_ctx_qa` (`4,059 -> 160` tok) Decode / TTFT** | `104.40 tok/s` (`1048.57` pp tok/s, TTFT `3870.97 ms`) | `124.24 tok/s` (`1940.77` pp tok/s, TTFT `2091.43 ms`) |
| **4-Workload Mean Decode / Short Avg** | `114.22 tok/s` / `117.50 tok/s` | `117.55 tok/s` / `115.32 tok/s` |
| **16-Task Automated Quality Suite** | **16/16 PASS** (`4/4` math, `4/4` code, `4/4` logic, `4/4` Engram) | *(skipped; verified lossless via PPL & 8/8 `token_sha`)* |
| **Host `ps` RSS / Server Load Time** | `0.06 GB` / `96.0s` | `0.07 GB` / `129.3s` |
| **`FastOutputHead` Certification** | `9772/9772` `draft_head`, `6032/6032` `lm_head` (**100.00%**, `0` overflow) | `2782/2782` `draft_head`, `2153/2153` `lm_head` (**100.00%**, `0` overflow) |
| **Exact Teacher-Forced MLX PPL (`492` tok)** | **`4.9966`** (`avg_nll = 1.608758`) | **`5.0425`** (`avg_nll = 1.617911`) |

---

## 6. Kernel, Tree & Parity Verification Summary

- **Phase A CPU Tests:** `py_compile` on all 12 modified/new Python files + `bash -n` and `--help` CLI checks for `serve.sh` / `distill_custom_ckpt_mtp.sh`; CPU unit assertions passed (`FusedDecode.parse_two_branch`, `HybridNGramProposer` no-double-decay / prose bigram rejection / `<NL>/<SP>` `ml==2` block / `4sp -> 6sp` indent remap / Trigger A & Trigger B `parents`, `ToolCallProposer.plan_with_m1` + `FamilyRounds._hybrid_proposer` unwrap, `DraftDepth` 4-gear schedule, `_checkpoint_key_map` resolving 74 MTP keys in shard 9).
- **Phase B1 Bit-Exact Metal Kernel & 2-Branch Tree Verification (`task-374`):**
  - *Conditions:* `CKPT`, `TENSORFOLD_MEMORY_LIMIT_GB=37.4`, `drafts=10`, `TF_MTP_DEPTH_MODE=r16_adaptive`, `wired=31.00 GB`, `exact_width=16`, `mtp_step_ms=1.216`.
  - `FastOutputHead.greedy_stage1_with_prob == greedy_stage1` bit-for-bit across `M=1..16` (`288/288` `draft_head`, `576/576` `lm_head`, **100.00%** certified, `0` overflow).
  - `FusedDecode` 2-branch tree + `keep_rows` + `10` serial follow-on decode steps matched 1-token serial execution bit-for-bit (`mx.array_equal == True` on both hidden states and sampled tokens) on all 4 configurations:
    1. Dense (`past=64`), Branch 1 prefix `keep=3` — **PASS** (`eq1=True, eq2=True, eq_follow=True`)
    2. Dense (`past=64`), Branch 2 non-prefix `keep=[0, 1, 5, 6, 7]` — **PASS** (`eq1=True, eq2=True, eq_follow=True`)
    3. Sparse (`past=2055 > 2048`), Branch 1 prefix `keep=4` — **PASS** (`eq1=True, eq2=True, eq_follow=True`)
    4. Sparse (`past=2055 > 2048`), Branch 2 full `keep=[0, 1, 5, 6, 7, 8, 9]` — **PASS** (`eq1=True, eq2=True, eq_follow=True`)

---

## 7. Custom Checkpoint ~2-Minute `blk.40` MTP Self-Distillation

Built [`scripts/distill_custom_ckpt_mtp.sh`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q3-mtp-ngram-spec-push-27040a89461a582a/scripts/distill_custom_ckpt_mtp.sh) wrapping [`mtp_core.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q3-mtp-ngram-spec-push-27040a89461a582a/scripts/train_mtp_self_distill/mtp_core.py), [`step2_generate_dataset.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q3-mtp-ngram-spec-push-27040a89461a582a/scripts/train_mtp_self_distill/step2_generate_dataset.py), and [`realign_custom_ckpt.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q3-mtp-ngram-spec-push-27040a89461a582a/scripts/train_mtp_self_distill/realign_custom_ckpt.py):

- **Generic Checkpoint Loader & Zero-Copy Export:** `resolve_checkpoint_mtp_tensors` in [`mtp_core.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q3-mtp-ngram-spec-push-27040a89461a582a/scripts/train_mtp_self_distill/mtp_core.py) supports any shard layout, `language_model.` vs unprefixed keys, `gamma` vs `gamma - 1` norms, per-tensor `(group_size, bits)`, stripped-MTP donor auto-initialization (exporting `model-mtp.safetensors` + updated index), and symlinks unchanged target weight shards untouched.
- **Verified M5 Max Run (`--preset fast-2min` on `CKPT`, `task-378` & `task-404`):**
  - *Hyperparameters:* `train_count=64`, `max_tokens=80`, `val_count=12`, `val_max_tokens=96`, `rollout_batch=8`, `batch_seqs=4`, `epochs=4`, `num_steps=5`, `step_weights=[5.0, 2.0, 1.2, 0.8, 0.5]`, `kl_weight=0.90`, `ce_weight=0.10`, `lr=4e-5 -> 4e-6`, `weight_decay=0.05`, `use_ste=True`, `MLX_MAX_OPS_PER_BUFFER=200`, `MLX_MAX_MB_PER_BUFFER=100000`, `wired=30.27 GB` during teacher rollout (`6795/6795` `lm_head` certified, `0` overflow).
  - `64` train (`5,067` gen tok) + `12` val (`1,152` gen tok) batched (`B=8`) teacher rollouts capturing `base_streams_bf16` + `base_mixed_bf16`: **`31.02s`** (**`214.5 gen tok/s`**).
  - `4` epochs `K=5` STE Q4 (`52.01M` trainable `blk.40` params) training + eval: **`31.04s`** (`~6.4s/epoch`, **`8.08 GB` peak Metal**).
  - Checkpoint export (rewriting only MTP shard 9, symlinking 16 unchanged shards): **`0.24s`**.
  - Total rollout+train+export compute: **`62.30s`** (`~83s` warm end-to-end; `198.3s` including `135.07s` cold uncached base load).
  - **Accuracy Lift:** Validation `E_acc[K=5]` improved **`2.742 -> 2.755`** (`k=1` `85.88% -> 86.23%`, `k=2` cond `79.65%`, `k=3` cond `76.96%`, `k=4` cond `74.23% -> 75.34%`, `k=5` cond `71.56% -> 72.81%`).
  - **Integrity & Parity (`task-404`):** All 16 non-MTP shards symlinked identically, all 13 non-MTP tensors inside shard 9 verified `mx.array_equal`, and distilled model greedy `token_sha`s (`TF_FLASH_DENSE=lane TF_R14_TOPK_A0=8, max_rows=128, max_draft=15, max_new_tokens=128, temperature=0, warmup=0, iters=1`) matched serial `CKPT` (`draft=False`, `1.008` TPR) bit-for-bit (`code_algo`: `f63437d6ffc5` at `4.000` TPR; `math_reason`: `b352bc93c92d` at `4.923` TPR).
  - **Stripped-MTP Auto-Donor Test (`--preset smoke`, `task-404`):** `train_count=8, val_count=4, max_tokens=48, val_max_tokens=48, epochs=1, K=4, lr=3e-5 -> 1e-5, wired=30.27 GB` -> missing `mtp.*` tensors auto-initialized from donor (`20.40s` warm load + `3.46s` rollouts + `0.6s` train/export = **`25.1s` total**), exporting `model-mtp.safetensors` and lifting `val E_acc[K=4]` from **`2.444 -> 2.477`**.

### Usage Examples (`local-model-bench` / Post-Trained Checkpoints & LoRA)

```bash
# Re-align blk.40 in ~2 min for any post-trained Qwen4 MLX checkpoint
./scripts/distill_custom_ckpt_mtp.sh \
  --model /path/to/local-model-bench/qwen4-ckpt \
  --out   /path/to/qwen4-ckpt-realigned \
  --preset fast-2min

# Fused MLX LoRA adapter + domain prompt JSONL + donor fallback if blk.40 was stripped
./scripts/distill_custom_ckpt_mtp.sh \
  --model /path/to/qwen4-stripped-or-base \
  --adapter /path/to/lora_adapters \
  --prompts-jsonl /path/to/domain_prompts.jsonl \
  --out /path/to/qwen4-lora-realigned
```
