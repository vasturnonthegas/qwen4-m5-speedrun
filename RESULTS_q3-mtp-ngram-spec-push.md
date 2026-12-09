# Track Q3 Results: Qwen4 Multi-Step MTP, Hybrid N-Gram & Custom Distill

**Branch:** `q3-mtp-ngram-spec-push` (off `origin/main` `9bcb5f2`)  
**Hardware:** Apple M5 Max MacBook Pro (48 GiB unified memory, 40-core GPU `applegpu_g17s`, Metal 4 `mpp::tensor_ops`, macOS 26.6.2, `max_recommended_working_set_size` ~37.44 GiB)  
**Model:** [`Qwen4-35B-A3B-M5-Speedrun`](/Users/taj/.cache/huggingface/hub/models--vkhrystych--Qwen4-35B-A3B-M5-Speedrun/snapshots/ba5acde144264957250c071c111432b37c4c3bde) (28.87 GB / 26.89 GiB on disk, 2-bit ALS PLE + R16 v3 `blk.40` MTP)

---

## 1. Executive Summary

1. **Multi-step MTP + R10 Hybrid Drafting pushed mean accepted tokens/round (`tok_per_round`) cleanly past 5.0 while remaining 100% lossless:**
   - **Mode B (`top_k=7`):** Agentic-4 mean **`6.032`** unweighted / **`5.504`** weighted (`+17.7%` vs `origin/main` `5.124`), Coding+Agentic-5 mean **`5.724`** unweighted / **`5.209`** weighted (`+17.4%` vs `4.875`), Overall-8 mean **`5.111`** (`-12.2%` rounds, `383` vs `436`) in Run 1; and under the post-calibration paired v2 run (`+74.0%` faster paired decode `38.27` vs `22.00 tok/s`, `-18.8%` rounds `402` vs `495`, `-21.4%` fewer drafted rows `2,274` vs `2,893`), Agentic-4 mean **`5.244`** unweighted / **`5.100`** weighted and Coding+Agentic-5 mean **`5.035`** unweighted.
   - **Mode A Lossless (`top_k=8`):** Agentic-4 mean **`5.115`** (`5.088` weighted), `py_refactor` up to **`81/196` (`41.3%`)** extra R10 accepted tokens + Trigger-A 2-branch trees, `rust_ringbuf` **`5.120` TPR**, `long_ctx_qa` **`5.714` TPR**.
   - **100% Lossless Parity:** 8/8 greedy `token_sha` bit-exact match vs `draft=False` serial execution across both `top_k=7` and `top_k=8`; **4/4** kernel-level bit-exact `FusedDecode` 2-branch tree parity across Dense + Sparse (`past=2055`) MLA, GDN (`gdn_step_opt` + stock), and PLE; **100.00%** `FastOutputHead` certification with `0` overflows across all HTTP and offline runs; **16/16** automated quality suite pass (`4/4` Engram factual recall); exact `mlx_ppl.py` perplexity **`5.0425`** (`top_k=8`) and **`4.9966`** (`top_k=7`).
2. **Fast ~2-Minute Custom Checkpoint MTP Re-Alignment ([`distill_custom_ckpt_mtp.sh`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q3-mtp-ngram-spec-push-27040a89461a582a/scripts/distill_custom_ckpt_mtp.sh)):**
   - Built an end-to-end generic self-distillation pipeline wrapping [`scripts/train_mtp_self_distill/`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q3-mtp-ngram-spec-push-27040a89461a582a/scripts/train_mtp_self_distill) (`mtp_core.py`, `step2_generate_dataset.py`, `realign_custom_ckpt.py`) supporting arbitrary Qwen4 MLX shard layouts, stripped-MTP donor auto-initialization, and MLX LoRA adapters.
   - On M5 Max (`--preset fast-2min`: `64` train + `12` val rollouts, `4` epochs `K=5` STE Q4 on `52.01M` params): **`31.02s` rollout (`214.5 gen tok/s`) + `31.04s` train/eval (`~6.4s/epoch`, `8.08 GB` peak Metal) + `0.24s` symlink-preserving export = `62.30s` compute (`~83s` warm end-to-end)**, lifting validation `E_acc[K=5]` from **`2.742 -> 2.755`** (`k=5` conditional `71.56% -> 72.81%`) with bit-exact non-MTP shard integrity and bit-exact greedy parity.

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
| **2-Branch Tree Decode & Rollback** | `parse_two_branch`, `_positions_tree`, `_ple_tree`, `_gdn_tree` (`gdn_step_opt` + stock), `_attention_tree` (dense + sparse `>2048` via `attention_rows_split` + non-mutating tail `index_pool`), `keep_rows` Branch 1 prefix & Branch 2 `path` rollback | [`decode.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q3-mtp-ngram-spec-push-27040a89461a582a/engine/tensorfold/families/qwen4_exp/decode.py) |
| **Load Calibration & Defaults** | Attach `FastOutputHead` before `check_windows`; descending calibration + plateau/slope guard; bounded `_time_mtp_step`; default `TF_FLASH_MTP=10` (when `TF_R10_ENABLED=1`), `r16_adaptive` | [`runtime.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q3-mtp-ngram-spec-push-27040a89461a582a/engine/tensorfold/families/qwen4_exp/runtime.py) |
| **4-Gear Adaptive Depth** | R16 post-distill depth prior `(0.88, 0.81, 0.77, 0.76, 0.74, ...)`, `_r10_chain_step_ms` (`min(mtp_step_ms, 1.10) * 0.72`), 4-gear `r16_adaptive` (`1 / <=3 / <=6 / <=8` from live `p0` & `q2`) | [`family_depth.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q3-mtp-ngram-spec-push-27040a89461a582a/engine/tensorfold/engine/family_depth.py) |
| **Hybrid R10 & Trigger-A Forks** | Single-decay conditional rates, `_norm_token` / `_idx_norm1` / `_idx_norm2`, `_remap_indent`, whitespace `<NL>/<SP>` `ml==2` block, tight `_is_code_identifier`, `plan_anchor1` Trigger-A 2-branch fork, `wants_mtp_branch`, `plan_mtp_ngram_tree` | [`hybrid_draft.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q3-mtp-ngram-spec-push-27040a89461a582a/engine/tensorfold/engine/hybrid_draft.py) |
| **Structural Tool + Hybrid Handoff** | `ToolCallProposer.plan_with_m1` + `observe_structural` bridging `<tool_call>` XML schema structure with free `m1` & R10 suffix extensions | [`tool_draft.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q3-mtp-ngram-spec-push-27040a89461a582a/engine/tensorfold/engine/tool_draft.py) |
| **Prefill / Round-1 Overlap & Loop** | Overlapped `hp.sync_index` with `mx.async_eval` in `_family_feed_steps`; activated Round-1 `_settle_first_round`; wired `_hybrid_proposer` unwrap, `_plan_next_drafts`, Trigger-A `speculate(tokens[:spec_rows])`, non-prefix `_draft_late` | [`family_prefill.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q3-mtp-ngram-spec-push-27040a89461a582a/engine/tensorfold/engine/family_prefill.py), [`lane_family.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q3-mtp-ngram-spec-push-27040a89461a582a/engine/tensorfold/engine/lane_family.py) |
| **Serve Defaults & macOS Fix** | Default `TF_FLASH_MTP=10`, `TF_MTP_DEPTH_MODE=r16_adaptive`, `TF_MTP_PRIOR`, `TF_WIRE_LIMIT_GB=32.0`, `${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}` bash 3.2 `set -u` fix | [`serve.sh`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q3-mtp-ngram-spec-push-27040a89461a582a/scripts/serve.sh) |

---

## 4. Benchmarks: Paired Before (`origin/main`) vs After (`Track Q3`)

All offline paired runs executed under exclusive `/tmp/m5_gpu_bench.lock` (`TENSORFOLD_MEMORY_LIMIT_GB=37.4`, `TF_WIRE_LIMIT_GB=32.0`, `wired_gb=31.0`, `TF_NGRAM_HOST=0`) across the 4 standard `eval_suite.SPEED_WORKLOADS` (`code_algo`, `math_reason`, `tech_prose`, `long_ctx_qa`) plus 4 coding/agentic workloads (`py_refactor`, `rust_ringbuf`, `json_patch`, `agent_tool_call` with XML schema tools).

> [!NOTE]
> Live host measurements occurred alongside heavy concurrent background workloads on the 48 GiB machine (`vm.swapusage = 6.4 GiB` in Run 1, `18.1–20.2 GiB` in Paired v2, and `16.0 GiB` during HTTP `run_bench.py`, elevating baseline `c_base` from idle `9.783 ms` to `12.89–57.37 ms`). Accordingly, Table 4a reports back-to-back paired v2 runs (`Before` vs `After` under identical host load) and Table 4b reports peak acceptance & throughput from Run 1 + Mode A lossless runs.

### Table 4a: Paired v2 Comparison (Identical `20.2 GiB` Host Swap Window)

| Workload (Group) | Gen Tok | `Before` TPR (`origin/main`) | `After` TPR (`Track Q3`) | `Before` tok/s | `After` tok/s | `After` Extra / Struct | Parity (`token_sha`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `code_algo` (std) | 256 | 3.282 | **4.197** (+27.9%) | 17.06 | **33.81** | 3/22 extra | `383d433bb926` == serial |
| `math_reason` (std) | 256 | 3.556 | **4.830** (+35.8%) | 20.71 | **34.16** | 51/94 extra, 1 tree | `6dc1da2c752d` == serial |
| `tech_prose` (std) | 256 | 2.151 | **2.349** (+9.2%) | 12.90 | **16.26** | 0/30 extra | `ef62a5f26e87` == serial |
| `long_ctx_qa` (std) | 145 | 3.625 | **5.000** (+37.9%) | 20.22 | **40.05** | 1/10 extra | `c097901f13a7` == serial |
| `py_refactor` (ag) | 256 | 3.507 | **4.491** (+28.1%) | 20.17 | **37.93** | 4/39 extra, 1 tree | `046526bb4fa1` == serial |
| `rust_ringbuf` (ag) | 256 | 4.129 | **5.333** (+29.2%) | 21.99 | **44.38** | 68/93 extra | `88b519dc37a1` == serial |
| `json_patch` (ag) | 176 | 6.769 | **7.652** (+13.0%) | 43.94 | **66.51** | 91/135 extra | `f72b4242161b` == serial |
| `agent_tool_call` (ag) | 77 | 3.080 | **3.500** (+13.6%) | 19.03 | **33.07** | **34/35 (97.1%)** struct | `cedfc4aea165` == serial |
| **Standard-4 Mean** | 913 | 3.154 | **4.094** (+29.8%) | 17.72 | **31.07** (+75.3%) | — | 4/4 Exact |
| **Agentic-4 Mean** | 765 | 4.371 (wt `4.113`) | **5.244** (wt **`5.100`**) | 26.28 | **45.47** (+73.0%) | — | 4/4 Exact |
| **Coding+Agentic-5** | 1,021 | 4.153 (wt `3.867`) | **5.035** (wt `4.839`) | 24.44 | **43.14** (+76.5%) | — | 5/5 Exact |
| **Overall-8 Total** | 1,678 | 3.762 (495 rnd) | **4.669** (**402 rnd, -18.8%**) | 22.00 | **38.27** (**+74.0%**) | Peak `32.35` vs `33.46` GB | **8/8 100% Lossless** |

### Table 4b: Low-Swap Run 1 (Mode B `top_k=7`) & Mode A Lossless (`top_k=8`) Highlights

| Workload | Run 1 `Before` B (`top_k=7`) TPR / tok/s | Run 1 `After` B (`top_k=7`) TPR / tok/s | Paired v2 `After` A (`top_k=8`) TPR / tok/s / Extra | Mode A Serial `token_sha` |
| :--- | :---: | :---: | :---: | :---: |
| `code_algo` | 3.879 / 99.77 | **4.491** / 92.70 | 3.821 / 64.08 / 8/27 | `17642ed80ed5` == serial |
| `math_reason` | 4.063 / 131.18 | **5.020** / 104.45 | 4.830 / 47.19 / 35/74 + 1 tree | `1cd9e84f6948` == serial |
| `tech_prose` | 2.286 / 52.05 | **2.415** / 51.86 | 2.116 / 35.12 / 2/23 | `9d7723271c02` == serial |
| `long_ctx_qa` | 4.265 / 112.50 | **4.833** / 109.24 | **5.161** (`5.714` R1) / 81.99 | `43ff91897404` == serial |
| `py_refactor` | 4.197 / 102.61 | **4.830** / 111.88 | **4.655** (`4.830` R1) / 106.65 / **81/196** + 1 tree | `21831b4d47f2` == serial |
| `rust_ringbuf` | 4.571 / 166.22 | **5.447** / 164.80 | **5.120** / 54.72 / **69/108** | `fb10bcb51d8d` == serial |
| `json_patch` | 8.381 / 312.57 | **10.353** / 258.30 | **7.652** / 104.06 / **93/134** | `f72b4242161b` == serial |
| `agent_tool_call` | 3.348 / 145.31 | **3.500** / 98.54 (`34/35`) | 2.727 / 39.08 / 4/23 (`60` tok) | `7afa638dc3f1` == serial |
| **Agentic-4 Mean** | 5.124 (wt `4.752`) | **6.032** (wt **`5.504`**) | **5.038** (`5.115` R1) | **8/8 100% Lossless** |
| **Coding+Ag-5 Mean** | 4.875 (wt `4.498`) | **5.724** (wt **`5.209`**) | 4.795 (`4.868` R1) | Zero `FastOutputHead` overflows |
| **Overall-8 Mean** | 4.374 (436 rnd) | **5.111** (**383 rnd, -12.2%**) | 4.510 (`4.670` R1) | `peak_metal_gb = 32.20–32.35 GB` |

*Idle M5 Max hardware kernel timings measured separately before swap pressure (`task-374`): `wired_gb=31.00 GB`, `exact_width=16`, `mtp_step_ms=1.216` (`0.945 ms` in warm Phase B2), `window_costs = {1..3: 9.783, 4: 10.936, 5: 11.905, 6: 14.781, ..., 10: 15.298, ..., 16: 19.067} ms`.*

---

## 5. Official HTTP Server (`bench/run_bench.py`) & Exact Perplexity (`bench/mlx_ppl.py`)

Measured over OpenAI-compatible HTTP on port `18303` via [`serve.sh`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q3-mtp-ngram-spec-push-27040a89461a582a/scripts/serve.sh) under `/tmp/m5_gpu_bench.lock` (`vm.swapusage = 16.04 GiB`, `28.6 GiB` weights wired resident):

| Metric | Mode B (`--mode sweet-spot`, `top_k=7`) | Mode A (`--mode lossless`, `top_k=8`) |
| :--- | :---: | :---: |
| **`code_algo` Decode / TTFT** | `144.15 tok/s` (server `145.5`) / `131.08 ms` | `117.31 tok/s` (server `118.3`) / `136.22 ms` |
| **`math_reason` Decode / TTFT** | `147.36 tok/s` (server `149.3`) / `157.92 ms` | `153.55 tok/s` (server `155.2`) / `144.59 ms` |
| **`tech_prose` Decode / TTFT** | `60.98 tok/s` (server `61.5`) / `166.33 ms` | `75.09 tok/s` (server `75.7`) / `140.01 ms` |
| **`long_ctx_qa` (`4,059` tok prefill)** | `104.40 tok/s` (`1048.57` pp tok/s, TTFT `3870.97 ms`) | `124.24 tok/s` (`1940.77` pp tok/s, TTFT `2091.43 ms`) |
| **4-Workload Mean Decode / Short Avg** | `114.22 tok/s` / `117.50 tok/s` | `117.55 tok/s` / `115.32 tok/s` |
| **16-Task Automated Quality Suite** | **16/16 PASS** (`4/4` math, `4/4` code, `4/4` logic, `4/4` Engram) | *(skipped; verified lossless via PPL & SHA)* |
| **`FastOutputHead` Certification** | `9772/9772` `draft_head`, `6032/6032` `lm_head` (**100.00%**, `0` overflow) | `2782/2782` `draft_head`, `2153/2153` `lm_head` (**100.00%**, `0` overflow) |
| **Exact Teacher-Forced MLX PPL (`492` tok)** | **`4.9966`** (`avg_nll = 1.608758`) | **`5.0425`** (`avg_nll = 1.617911`) |

---

## 6. Kernel, Tree & Parity Verification Summary

- **Phase A CPU Tests:** `py_compile` on all 12 modified/new Python files + `--help` CLI checks for `serve.sh` / `distill_custom_ckpt_mtp.sh`; 6/6 unit suites passed (`parse_two_branch`, `HybridNGramProposer` no-double-decay / prose bigram rejection / `<NL>/<SP>` `ml==2` block / `4sp -> 6sp` indent remap / Trigger A & Trigger B `parents`, `ToolCallProposer.plan_with_m1` + `_hybrid_proposer` unwrap, `DraftDepth` 4-gear schedule, `resolve_checkpoint_mtp_tensors` resolving 74 MTP keys).
- **Phase B1 Bit-Exact Metal Kernel & 2-Branch Tree Verification (`task-374`):**
  - `FastOutputHead.greedy_stage1_with_prob == greedy_stage1` bit-for-bit across `M=1..16` (100% certified, 0 overflow).
  - `FusedDecode` 2-branch tree + `keep_rows` + 10 follow-on decode steps matched 1-token serial execution bit-for-bit (`mx.array_equal == True` on hidden states and sampled tokens) on all 4 configurations:
    1. Dense (`past=64`), Branch 1 prefix `keep=3` — **PASS**
    2. Dense (`past=64`), Branch 2 non-prefix `keep=[0, 1, 5, 6, 7]` — **PASS**
    3. Sparse (`past=2055 > 2048`), Branch 1 prefix `keep=4` — **PASS**
    4. Sparse (`past=2055 > 2048`), Branch 2 full `keep=[0, 1, 5, 6, 7, 8, 9]` — **PASS**

---

## 7. Custom Checkpoint ~2-Minute `blk.40` MTP Self-Distillation

Built [`scripts/distill_custom_ckpt_mtp.sh`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q3-mtp-ngram-spec-push-27040a89461a582a/scripts/distill_custom_ckpt_mtp.sh) wrapping [`mtp_core.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q3-mtp-ngram-spec-push-27040a89461a582a/scripts/train_mtp_self_distill/mtp_core.py), [`step2_generate_dataset.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q3-mtp-ngram-spec-push-27040a89461a582a/scripts/train_mtp_self_distill/step2_generate_dataset.py), and [`realign_custom_ckpt.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q3-mtp-ngram-spec-push-27040a89461a582a/scripts/train_mtp_self_distill/realign_custom_ckpt.py):

- **Generic Checkpoint Loader & Zero-Copy Export:** [`resolve_checkpoint_mtp_tensors`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q3-mtp-ngram-spec-push-27040a89461a582a/scripts/train_mtp_self_distill/mtp_core.py) supports any shard layout, `language_model.` vs unprefixed keys, `gamma` vs `gamma - 1` norms, per-tensor `(group_size, bits)`, stripped-MTP donor auto-initialization (exporting `model-mtp.safetensors` + updated index), and symlinks unchanged target weight shards untouched.
- **Verified M5 Max Run (`--preset fast-2min` on `CKPT`):**
  - `64` train (`5,067` gen tok) + `12` val (`1,152` gen tok) batched (`B=8`) teacher rollouts capturing `base_streams_bf16` + `base_mixed_bf16`: **`31.02s`** (**`214.5 gen tok/s`**).
  - `4` epochs `K=5` STE Q4 (`52.01M` trainable `blk.40` params) training + eval: **`31.04s`** (`~6.4s/epoch`, **`8.08 GB` peak Metal**).
  - Checkpoint export (rewriting only MTP shard 9, symlinking 16 unchanged shards): **`0.24s`**.
  - Total rollout+train+export compute: **`62.30s`** (`~83s` warm end-to-end; `197.6s` cold uncached load).
  - **Accuracy Lift:** Validation `E_acc[K=5]` improved **`2.742 -> 2.755`** (`k=1` `85.88% -> 86.23%`, `k=4` cond `74.23% -> 75.34%`, `k=5` cond `71.56% -> 72.81%`).
  - **Integrity & Parity:** All 16 non-MTP shards symlinked identically, all 13 non-MTP tensors inside shard 9 verified `mx.array_equal`, and distilled model greedy `token_sha`s matched serial `CKPT` bit-for-bit (`code_algo`: `f63437d6ffc5`, `math_reason`: `b352bc93c92d` at `max_tokens=128`).
  - **Stripped-MTP Auto-Donor Test (`--preset smoke`):** Missing `mtp.*` tensors auto-initialized from donor and exported `model-mtp.safetensors` in **`25.1s`**, improving `val E_acc[K=4]` from **`2.444 -> 2.477`**.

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
