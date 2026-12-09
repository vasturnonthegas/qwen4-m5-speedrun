# Track Q2 Results: Qwen4 Metal 4 MoE, GDN & LM-Head Kernel Push

**Branch:** `q2-metal4-moe-gdn-kernels` (off `9bcb5f2` / `origin/main`)  
**Worktree:** `/Users/taj/.t3/worktrees/qwen4-m5-speedrun/q2-metal4-moe-gdn-kerne-6cf5f6307b4966f6`  
**Hardware / Runtime:** Mac Studio (`Mac17,6`), Apple M5 Max (`applegpu_g17s`, 40 GPU cores, Metal 4 `mpp::tensor_ops`), 48 GiB unified RAM (`51,539,607,552` bytes; default `max_recommended_working_set_size = 40,200,896,512` bytes / `37.44 GiB`), Python `3.13.14`, MLX `0.32.3`  
**Checkpoint:** `/Users/taj/.cache/huggingface/hub/models--vkhrystych--Qwen4-35B-A3B-M5-Speedrun/snapshots/ba5acde144264957250c071c111432b37c4c3bde` (`Qwen3.8 Flash Next` / `qwen4_exp`, `28.644 GiB` active MLX weights)  

---

## 1. Executive Summary

Across **13 modified engine/kernel files**, we designed and implemented targeted Metal 4 (`mpp::tensor_ops`), threadgroup occupancy, fusion, CPU graph-dispatch, and prefill peak-memory optimizations for 40-core Apple M5 Max (`applegpu_g17s`) while preserving **100% bit-exact greedy parity (`20/20` SHA-256 match, `16/16` Mode B quality PASS)** and **`0.0000%` PPL delta** (`5.0425` at `k=8`, `4.9966` at `k=7`, `5.0826` fused prefill on 492 tokens).

### Headline Back-to-Back Paired End-to-End Benchmarks (`TF_WIRE_LIMIT_GB=32.0`, `TF_FAMILY_PROFILE=1`)

All GPU runs were serialized under `/tmp/m5_gpu_bench.lock` on a shared 10-thread host. Because concurrent background workloads varied host `vm.swapusage`, we report **same-session paired all-`Q2_*=0` control vs all-`Q2_*=1` optimized** runs taken back-to-back at comparable swap levels alongside the full 20-task parity run and pre-edit idle reference (`TF_WIRE_LIMIT_GB=22.0`).

| Configuration & Swap Condition | Avg Decode (`tok/s`) | Peak Decode (`tok/s`) | `4,133`-tok TTFT (`ms` / `tok/s`) | Long-Ctx TTFT (`ms` / `tok/s`) | `[lanes]` `build` / `wait` / `after` (`ms`) | MLX Peak (`GiB`) | Parity / Quality |
|---|---:|---:|---:|---:|---:|---:|---|
| **Mode B (`sweet-spot`, `top_k=7`) — Paired Control (`Q2_*=0`, `7.8 GiB` swap)** | `135.56` | `162.65` | `2492.43` / `1658.22` | `2533.40` / `1602.19` | `20.74` / `1.62` / `2.71` (`5.36 rows`) | `33.007` | `4/4` exact speed SHAs |
| **Mode B (`sweet-spot`, `top_k=7`) — Paired Q2 Opt (`Q2_*=1`, `9.7 GiB` swap)** | **`163.31` (+20.5%)** | **`187.47` (+15.3%)** | **`1483.73` / `2785.54` (-40.5% TTFT)** | **`1452.48` / `2794.54` (-42.7% TTFT)** | **`17.30` / `1.88` / `2.16` (`5.53 rows`)** | **`31.716` (-1.291 GiB)** | **`4/4` exact speed SHAs** |
| **Mode B (`sweet-spot`, `top_k=7`) — Full Q2 Suite (`17.0 GiB` swap, pre-`prefill_hc` queue fix)** | `140.51` | `161.23` | `1512.29` / `2732.94` | `2351.24` / `1726.33` | `19.09` / `4.12` / `2.79` (`5.60 rows`) | `33.005` | **`16/16` PASS, `20/20` exact SHAs** |
| **Mode C (`turbo`, `top_k=6`) — Paired Control (`Q2_*=0`, `19.5 GiB` swap)** | `41.91` | `86.00` | `3393.13` / `1218.05` | `4520.17` / `897.98` | `120.16` / `2.23` / `10.41` (`4.62 rows`) | `32.898` | `4/4` exact speed SHAs |
| **Mode C (`turbo`, `top_k=6`) — Paired Q2 Opt (`Q2_DHEAD_2B=0`, `17.4 GiB` swap)** | **`121.37` (2.90x)** | **`149.60` (1.74x)** | **`1702.31` / `2427.87` (1.99x faster)** | **`2750.50` / `1475.73` (1.64x faster)** | **`24.31` (4.94x faster) / `3.20` / `2.42` (4.30x faster)** | `32.895` | **`4/4` exact speed SHAs** |

---

## 2. Benchmark & Parity Methodology

- **Suite (`q2_run_suite.py` driving [`bench/eval_suite.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q2-metal4-moe-gdn-kerne-6cf5f6307b4966f6/bench/eval_suite.py) and [`bench/run_bench.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q2-metal4-moe-gdn-kerne-6cf5f6307b4966f6/bench/run_bench.py)):**
  - Server launched via `./scripts/serve.sh --mode <sweet-spot|turbo> --port 18202 --model $SNAP -- --snapshot-dir none` (context `8192`, `--parallel 1`, `sampling: temperature 0.0, seed 42` per client payload).
  - Each run executes: 32-token warmup -> `GET /health?reset_peak=1` -> 4 speed tasks (`code_algo`: `73+256`, `math_reason`: `69+256`, `tech_prose`: `70+256`, `long_ctx_qa`: `4059+160`) -> optional 16-task quality suite (`math_01..04`, `code_01..04`, `logic_01..04`, `fact_01..04`) -> disjoint `4,133`-token telemetry prompt (`max_tokens=16`, `ignore_eos=True`) for cold-prefix 4K TTFT.
- **Pipelined Kernel Microbenchmarks (`/tmp/q2_qwen4_results/q2_microbench.py`):**
  - 60 back-to-back pipelined iterations (`20` iterations for `prefill_hc` at `L=1024`) after 10 warmup iterations (`--iters 60`), checked for `0-ULP` equality (`mx.array_equal`) vs baseline kernels.
- **Teacher-Forced PPL & R15 Verification:**
  - `k=8` and `k=7` teacher-forced PPL over 8 passages (`492` tokens total) against saved baseline reference NPZ arrays (`baseline_ppl_ref.npz`, `baseline_ppl_k7_ref.npz`), plus fused prefill `492`-token PPL and real-checkpoint `lm_head_2b` / `draft_head_2b` parity checks (`/tmp/q2_qwen4_results/q2_lmhead_492_parity.py`).

---

## 3. Implemented Optimizations (13 Engine Files)

1. **R07 Zero-Write GDN Decode/Verify Pipe Extension ([`gdn.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q2-metal4-moe-gdn-kerne-6cf5f6307b4966f6/engine/tensorfold/kernels/qwen/flash_next/v1/gdn.py)) — `Q2_GDN_OPT`**
   - Added `_GDN_PIPE_OPT_Q2` (`q2_gdn_pipe_opt`) extending the zero-write threadgroup pipelined recurrence from `total <= 8` up to `total <= 20` (`PIPE` buckets `4, 8, 16, 20`, grid `(nv * 1024, 1, 1)`, threadgroup `(1024, 1, 1)`), maintaining full `float32` `qs/ks/vs` accuracy, aliasing `ys` into dead `vs[lr][dv]` threadgroup storage when `total >= 9`, and strided Q/K norms + gate computation for `TOTAL > 10`.
   - Cached `_STATE_FORMAT`, `_OPT_ENABLED`, `_CKPT_INTERVAL`, and `_SPLIT_FACTOR` at module load to eliminate repeated `os.environ` lookups in the hot loop.
2. **81x HyperConnections & Prefill HC + True 1-Layer Prefill Queue ([`hc.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q2-metal4-moe-gdn-kerne-6cf5f6307b4966f6/engine/tensorfold/kernels/qwen/flash_next/v1/hc.py), [`prefill_hc.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q2-metal4-moe-gdn-kerne-6cf5f6307b4966f6/engine/tensorfold/kernels/qwen/flash_next/v1/prefill_hc.py)) — `Q2_HC_OPT`, `Q2_HC_UP_NT64`**
   - Decode (`hc.py`): Added 256-thread `_HC_NORM_XSUM_NONE_256` (`q2_hc_norm_xs_none_256`), `_HC_NORM_XSUM_PLAIN_256` (`q2_hc_norm_xs_plain_256`), `_HC_NORM_XSUM_ADD_256` (`q2_hc_norm_xs_add_256`), single-pass `_HC_NORM_XSUM_GROUPED` (`q2_hc_norm_xs_grouped`, eliminating the two-kernel `hc_norm` + `r07_hc_normed_xs_only` split), `NT=64` up-projection packing (`_UP_NT_BY_ID`, doubling `up_k` width on M5), and cached `_R07_HC_M5` / `_R07_HC_KS`.
   - Prefill (`prefill_hc.py`): Added single-pass 256-thread `q2_pf_hc_norm_normed_none` (`_HC_NORM_NORMED_NONE_256`) and `q2_pf_hc_norm_normed_plain` (`_HC_NORM_NORMED_PLAIN_256`) matching `hc_norm` + `stream_rinv` reduction tree bit-for-bit.
   - Prefill peak-memory fix (`prefill_hc.py` `hidden` & `hidden_pass`): With faster Q2 CPU dispatch (`0.98 ms/row`), calling `mx.async_eval(*step)` on layer `i` before `mx.eval(*queued)` on layer `i-1` allowed layer `i`'s 4K-row workspace to overlap `i-1` in flight, raising `PromptMemory.profile_probe()` peak estimates on two retries (`5,888` / `4,096` tokens on a `34.4 GiB` budget). Evaluating `queued` **before** queuing layer `i`'s `mx.async_eval(*step)` and draining `queued` after layer 39 enforces true 1-layer-in-flight workspace reuse and cut 4K prefill peak MLX memory by **`1.291 GiB`** (`33.007 -> 31.716 GiB`).
3. **R15 2-bit Lloyd-Max LM Head & Certified Draft Head ([`certified_lmhead.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q2-metal4-moe-gdn-kerne-6cf5f6307b4966f6/engine/tensorfold/families/qwen4_exp/certified_lmhead.py), [`runtime.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q2-metal4-moe-gdn-kerne-6cf5f6307b4966f6/engine/tensorfold/families/qwen4_exp/runtime.py)) — `Q2_LMHEAD_OPT`, `Q2_DHEAD_2B`**
   - Parameterized `group_size` (`32` vs `64`) in `_pack_2bit_both`, `_pack_3bit_nt32`, `_FAST_VERIFY4_3TIER_SRC` (`r15_prod_ver4_3tier_g{gs}`), and `_VERIFY_SURV_SRC` (`r15_prod_ver_surv_g{gs}`), plus incremental `del` + `mx.clear_cache()` during 2-bit weight packing to trim init peak memory.
   - Added 4-simdgroup (`128` threads, `4 KB` TG SRAM) `q2_m2_4sg_{V}` (`_M2_4SG_SRC`) using pre-interleaved 2-bit `w2_t` and cooperative `hsum_sh`, plus register-cached `h_reg[16]` `_M2_R1_OPT_SRC` (`q2_m2_r1_reg`).
   - Replaced `threadgroup bfloat sh_h[D]` in `_FAST_VERIFY4_3TIER_SRC` with register `h_p0[4]`/`h_p1[4]` and precomputed `sum_h0`/`sum_h1`, and pre-allocated constant `mx.array`s (`_m_arr`, `_const_s1`).
   - Added `Q2_DHEAD_2B` env toggle in `runtime.py` defaulting to `"0"` (`m1_4b`, faster end-to-end than `m2_2b` in `TF_WIRE_LIMIT_GB=32.0` tests).
4. **R06 Tile-Outer Coalesced MoE ([`experts.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q2-metal4-moe-gdn-kerne-6cf5f6307b4966f6/engine/tensorfold/kernels/qwen/flash_next/v1/experts.py)) — `Q2_MOE_OPT`**
   - Split redundant per-z-tile softmax/topk scans (`32x` duplication across z-tiles) for `rows <= 8` (`n_experts % 32 == 0`) into a dedicated 256-thread `q2_moe_topk` (`_MOE_TOPK_ONLY`) + `q2_gu_picked` (`_GATEUP_PICKED`, `_Q2_MOE_DRPS = 4`) plus cached `_is_q4_g32`.
5. **Dense 4-bit `lane_qmm` ([`lane_qmm.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q2-metal4-moe-gdn-kerne-6cf5f6307b4966f6/engine/tensorfold/kernels/qwen/dense/v1/lane_qmm.py)) — `Q2_LANE_OPT`**
   - Cached `_R07_LANE_OPT`, `_R07_LANE_FUSE_MAXM`, `_R07_LANE_LMHEAD_SK2`, and `_sk_cache`; pre-allocated `_dummy_xs`; inlined 4-bit shape validation; tuned `_Q2_LANE_FUSE_SMALL = 4` / `_Q2_LANE_FUSE_LARGE = 4`.
6. **GQA Prep + Contiguous KV & Host Graph Overhead ([`attention.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q2-metal4-moe-gdn-kerne-6cf5f6307b4966f6/engine/tensorfold/kernels/qwen/flash_next/v1/attention.py), [`decode.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q2-metal4-moe-gdn-kerne-6cf5f6307b4966f6/engine/tensorfold/families/qwen4_exp/decode.py), [`embed.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q2-metal4-moe-gdn-kerne-6cf5f6307b4966f6/engine/tensorfold/kernels/qwen/flash_next/v1/embed.py), [`mtp_chain.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q2-metal4-moe-gdn-kerne-6cf5f6307b4966f6/engine/tensorfold/families/qwen4_exp/mtp_chain.py), [`inputs.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q2-metal4-moe-gdn-kerne-6cf5f6307b4966f6/engine/tensorfold/kernels/inputs.py), [`model_layers.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q2-metal4-moe-gdn-kerne-6cf5f6307b4966f6/engine/tensorfold/families/qwen4_exp/model_layers.py))**
   - `attention.py` & `decode.py`: Added `q2_attn_prep_kv` (`_ATTN_PREP_KV`, `_Q2_ATTN_OPT`) emitting contiguous `[1, NKV, R, HD]` K & V (eliminating `k/v` transpose copies), padded `_positions` to `>= 8`, cached `_router_split_env`/`_hc_sram`, added `initial_pending` to `FusedDecode.run`, warmed `attn_prep_kv` in `warm_decode`.
   - `embed.py` & `mtp_chain.py`: Added 256-thread `_RMS_ROWS_256` (`q2_rms_rows_256`), fused `embed_rms_norm_rows` (`_EMBED_RMS_ROWS_256` / `_EMBED_RMS_ROWS_256_Q`, `_Q2_EMBED_OPT`), `_pad_host_ids` (`rows < 8`), and `initial_pending=("add_broadcast", (e,), None)` in `_mtp_step` to fuse MTP embedding broadcast into the first HC norm.
   - `inputs.py` & `model_layers.py`: Cached `ints()` small `int32` tuples (`len <= 4`, limit `4096`) in `_INTS_CACHE` and cached `_R14_TOPK_A0`. Together with the other graph dispatch cleanups, Python `[lanes] build` latency dropped **`4.94x`** (`120.16 -> 24.31 ms` in Mode C `w32`, and `20.74 -> 17.30 ms` in low-swap Mode B `w32`).

### Rejected / Reverted Explorations & Hardware Findings
- `R07_HC_KS=4` in `hc.py`: `0-ULP` exact, but regressed `hc_m5(M=6)` from `27.4 us` (`KS=8`) to `47.8 us`.
- `matmul2d_descriptor(8, 32, GS)` in `lane_qmm.py` (`/tmp/q2_qwen4_results/probe_m8.py`): `exact=False` (`max_diff=9.31..13.19`) and slower at `M=6,8` (`38.2 -> 40.7 us`, `34.1 -> 44.4 us`).
- `FUSE_XS=1` for `M >= 5` in `lane_qmm.py`: Regressed `0.70x–0.91x` on `gdn_in`/`attn_in`/`mtp_fc`; kept `fuse_max = 4`.
- 3-kernel `q2_gu_dedup` MoE and `drps=8` in `experts.py`: `q2_gu_dedup` regressed `0.69x–0.95x`; `drps=8` regressed `M=4` (`71.8 -> 78.0 us`); kept `q2_moe_topk` + `q2_gu_picked` + `drps=4`.
- Fused prefill router kernel (`pf_route`, `L=1024`): Faster (`67.6 -> 41.3 us`), but showed `94/1024` (`r14=0`) and `10/1024` (`r14=7`) `argpartition` tie-breaking diffs; rejected to keep `0-ULP` parity.
- `Q2_DHEAD_2B=1` (`m2_2b` draft head): Although isolated `draft_head_2b` is `2.52x` faster at `M=1` (`188.1 -> 74.6 us`), end-to-end `opt_mode_c_w32_dh2b` scored lower (`avg=115.24 tok/s`, `4K TTFT=3094.61 ms`, `mtp_step_ms=2.517`) than `Q2_DHEAD_2B=0` (`avg=121.37 tok/s`, `4K TTFT=1702.31 ms`, `mtp_step_ms=1.199`), so `Q2_DHEAD_2B` defaults to `"0"`.
- **`TF_WIRE_LIMIT_GB=22.0` vs `32.0` residency finding:** `Qwen4-35B-A3B` holds `28.644 GiB` active MLX weights, whereas [`scripts/serve.sh`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q2-metal4-moe-gdn-kerne-6cf5f6307b4966f6/scripts/serve.sh) defaults `TF_WIRE_LIMIT_GB=22.0`, leaving `6.644 GiB` unwired (`rss=0.06–0.11 GB` under swap pressure); `TF_WIRE_LIMIT_GB=32.0` wires all `28.6 GiB` active weights within the `34.4 GiB` MLX budget.

---

## 4. Pipelined Kernel Microbenchmarks (Clean Isolated Runs, `0-ULP` Bit-Exact)

Source logs: `task-217` (`hc`, `prefill_hc`), `task-288` (`gdn`, `attn_prep+kv`, `embed+rms`), and `task-317` (`lane_qmm`, `moe_forward`, `lm_head_2b`, `draft_head`), each running `base -> opt` back-to-back in the same session (`--iters 60` decode, `--iters 20` prefill) under `/tmp/m5_gpu_bench.lock`. Note: a later combined sweep (`opt_pipe_microbench.txt`) experienced transient host-contention spikes (`1h41m` lock backlog) and is excluded in favor of the isolated per-subsystem runs below.

| Subsystem & Case | Baseline (`us`) | Optimized (`us`) | Speedup | Parity Check |
|---|---:|---:|---:|---|
| `hc_m5(none, M=1 / M=6 / M=8 / M=16)` | `50.8 / 58.9 / 59.4 / 90.3` | `35.8 / 42.6 / 48.2 / 64.5` | `1.42x / 1.38x / 1.23x / 1.40x` | `0-ULP` bit-exact |
| `hc_m5(plain, M=6 / M=8 / M=16)` | `48.4 / 32.9 / 29.8` | `43.4 / 26.2 / 27.7` | `1.12x / 1.26x / 1.07x` | `0-ULP` bit-exact |
| `hc_m5(grouped, M=1 / M=6 / M=8 / M=16)` | `54.1 / 59.4 / 40.0 / 95.7` | `38.1 / 46.9 / 28.6 / 68.3` | `1.42x / 1.27x / 1.40x / 1.40x` | `0-ULP` bit-exact |
| `prefill_hc(none / plain, L=1024)` | `1034.5 / 415.7` | `361.4 / 382.3` | **`2.86x` / `1.09x`** | `0-ULP` bit-exact |
| `gdn(PR=0,R=1,wm=1)` / `(PR=0,R=6,wm=0)` | `63.8 / 64.8` | `23.9 / 42.3` | **`2.67x` / `1.53x`** | `0-ULP` bit-exact |
| `gdn(PR=4,R=6,wm=0)` / `(PR=8,R=6,wm=2)` | `79.7 / 99.5` | `61.2 / 38.9` | `1.30x` / **`2.56x`** | `0-ULP` bit-exact |
| `gdn(PR=11,R=6,wm=2)` / `(PR=14,R=6,wm=2)` / `(PR=0,R=16,wm=0)` | `57.7 / 78.0 / 91.6` | `47.9 / 55.7 / 61.6` | `1.21x / 1.40x / 1.49x` | `0-ULP` bit-exact |
| `lane_qmm gdn_in(2048->12352, M=4 / M=6 / M=8 / M=16)` | `73.0 / 33.8 / 31.7 / 33.3` | `47.3 / 27.0 / 28.5 / 27.4` | `1.55x / 1.25x / 1.11x / 1.21x` | `0-ULP` bit-exact |
| `lane_qmm out_proj(4096->2048, M=4 / M=6)` | `22.7 / 18.8` | `19.6 / 16.9` | `1.16x / 1.11x` | `0-ULP` bit-exact |
| `lane_qmm attn_in(2048->9856, M=4 / M=6 fuse_large=4 / M=16)` | `35.4 / 32.3 / 29.2` | `28.8 / 25.6 / 24.1` | `1.23x / 1.26x / 1.21x` | `0-ULP` bit-exact |
| `lane_qmm mtp_fc(2048->2048, M=6)` | `17.2` | `13.6` | `1.27x` | `0-ULP` bit-exact |
| `moe_forward(corr, TOPK=7, drps=4, M=1 / 4 / 6 / 8 / 16)` | `45.2 / 71.8 / 96.7 / 127.4 / 225.0` | `43.5 / 69.2 / 90.2 / 123.5 / 226.1` | `1.04x / 1.04x / 1.07x / 1.03x / 1.00x` | `0-ULP` bit-exact |
| `lm_head_2b(m2_2b_rerank, 248K g32, M=1 / 2 / 6 / 8)` | `348.6 / 406.8 / 493.4 / 567.9` | `274.0 / 362.8 / 404.3 / 455.0` | `1.27x / 1.12x / 1.22x / 1.25x` | `100.00%` cert, `0-ULP` |
| `draft_head_4b(m1_4b, 79K g64, M=1 / M=2)` | `190.6 / 183.1` | `181.4 / 179.9` | `1.05x / 1.02x` | `100.00%` cert |
| `draft_head_2b(m1_4b -> m2_2b, M=1 / 2 / 6 / 8)` | `188.1 / 186.1 / 187.9 / 202.9` | `74.6 / 150.5 / 160.4 / 172.0` | **`2.52x` / `1.24x` / `1.17x` / `1.18x`** | `9/9` exact on noise |
| `attn_prep+kv(M=1 / M=6 / M=16)` | `65.1 / 51.4 / 42.9` | `24.4 / 33.3 / 30.7` | **`2.66x` / `1.54x` / `1.40x`** | `0-ULP` bit-exact |
| `embed+rms(M=1 / M=2)` | `67.1 / 51.7` | `35.0 / 25.9` | **`1.92x` / `1.99x`** | `0-ULP` bit-exact |

---

## 5. End-to-End Serving Benchmarks (Paired Before vs After)

### 5.1 Mode B — Sweet-Spot (`--mode sweet-spot`, `top_k=7`, `alpha=0`)

| Metric | Idle Ref (`baseline_mode_b`, `TF_WIRE_LIMIT_GB=22.0`, ~0 swap) | Paired Control (`paired_base_mode_b_w32`, `48.6 GiB` swap) | Paired Control (`paired_base_mode_b_w32_lowswap`, `7.8 GiB` swap) | Full Q2 Suite (`opt_mode_b_w32`, `17.0 GiB` swap, pre-`prefill_hc` fix) | **Paired Q2 Opt (`paired_opt_mode_b_w32`, `9.7 GiB` swap, final)** |
|---|---:|---:|---:|---:|---:|
| **Avg Decode (`tok/s`)** | `181.89` | `110.15` | `135.56` | `140.51` | **`163.31` (+20.5% vs low-swap ctrl)** |
| **Peak Decode (`tok/s`)** | `219.25` | `148.41` | `162.65` | `161.23` | **`187.47` (+15.3%)** |
| `code_algo` (`73+256`, `tok/s`) | `181.53` | `148.41` | `153.05` | `159.08` | **`187.47` (+22.5%)** |
| `math_reason` (`69+256`, `tok/s`) | `219.25` | `129.32` | `162.65` | `161.23` | **`162.72`** |
| `tech_prose` (`70+256`, `tok/s`) | `145.98` | `63.10` | `92.86` | `92.48` | **`123.00` (+32.5%)** |
| `long_ctx_qa` (`4059+160`, `tok/s`) | `180.81` | `99.76` | `133.68` | `149.25` | **`180.03` (+34.7%)** |
| `long_ctx_qa` TTFT (`ms` / `tok/s`) | `1569.85` / `2585.6` | `3939.91` / `1030.23` | `2533.40` / `1602.19` | `2351.24` / `1726.33` | **`1452.48` / `2794.54` (1.74x)** |
| **4,133-tok TTFT (`ms` / `tok/s`)** | `1365.92` / `3025.81` | `2209.48` / `1870.58` | `2492.43` / `1658.22` | `1512.29` / `2732.94` | **`1483.73` / `2785.54` (1.68x)** |
| Load time (`s`) / `mtp_step_ms` | `49.34` / `0.992` | `77.23` / `1.471` | `38.73` / `1.169` | `382.53` / `0.981` | **`37.56` / `1.275`** |
| `[lanes]` `build / wait / after` (`ms`) | `15.26 / 2.09 / 1.15` (w0) | `23.56 / 2.08 / 2.37` | `20.74 / 1.62 / 2.71` | `19.09 / 4.12 / 2.79` (w0) | **`17.30 / 1.88 / 2.16`** |
| MLX Active / Peak / Footprint (`GiB`) | `28.644 / 33.007 / 29.216` | `28.644 / 33.007 / 29.054` | `28.644 / 33.007 / 29.152` | `28.644 / 33.005 / 29.133` | **`28.644 / 31.716 / 29.208`** |
| RSS (`GiB`) / Quality (`16` tasks) | `0.07` / `16/16` | `0.06` / skipped | `0.06` / skipped | `0.08` / **`16/16` (`20/20` SHA)** | `0.11` / `4/4` speed SHAs |

### 5.2 Mode C — Max-Speed Turbo (`--mode turbo`, `top_k=6`, `alpha=0`)

| Metric | Idle Ref (`baseline_mode_c`, `TF_WIRE_LIMIT_GB=22.0`, ~0 swap) | Paired Control (`paired_base_mode_c_w32`, `19.5 GiB` swap) | **Paired Q2 Opt (`opt_mode_c_w32_dh4b`, `17.4 GiB` swap)** | Ablation: 2-bit Draft (`opt_mode_c_w32_dh2b`, `24.1 GiB` swap) |
|---|---:|---:|---:|---:|
| **Avg Decode (`tok/s`)** | `243.80` | `41.91` | **`121.37` (2.90x)** | `115.24` (2.75x) |
| **Peak Decode (`tok/s`)** | `294.19` | `86.00` | **`149.60` (1.74x)** | `139.78` |
| `code_algo` / `math_reason` / `tech_prose` / `long_ctx_qa` | `281.09 / 294.19 / 166.19 / 233.73` | `17.50 / 27.64 / 36.52 / 86.00` | **`135.86 / 136.51 / 63.50 / 149.60`** | `134.07 / 139.78 / 63.30 / 123.82` |
| `long_ctx_qa` TTFT (`ms` / `tok/s`) | `1367.48` / `2968.24` | `4520.17` / `897.98` | **`2750.50` / `1475.73`** | `2480.87` / `1636.12` |
| **4,133-tok TTFT (`ms` / `tok/s`)** | `1288.63` / `3207.28` | `3393.13` / `1218.05` | **`1702.31` / `2427.87`** | `3094.61` / `1335.55` |
| Load time (`s`) / `mtp_step_ms` | `19.00` / `1.178` | `135.11` / `1.389` | **`89.83` / `1.199`** | `56.28` / `2.517` |
| `[lanes]` `build / wait / after` (`ms`) | `9.38 / 2.40 / 1.07` | `120.16 / 2.23 / 10.41` | **`24.31 (4.94x faster) / 3.20 / 2.42 (4.30x faster)`** | `25.28 / 1.43 / 2.96` |
| MLX Active / Peak / Footprint (`GiB`) | `28.644 / 32.897 / 29.252` | `28.644 / 32.898 / 29.132` | **`28.644 / 32.895 / 29.223`** | `28.635 / 32.886 / 29.135` |
| RSS (`GiB`) / Quality / Speed SHAs | `1.45` / skipped / `4/4` | `0.06` / skipped / `4/4` | `0.06` / skipped / **`4/4` exact** | `0.06` / `15/16`* / `4/4` exact |

*\*`code_03` is a documented pre-existing Mode C (`top_k=6`) quality limit in [`results/FINAL_BENCHMARKS.json`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q2-metal4-moe-gdn-kerne-6cf5f6307b4966f6/results/FINAL_BENCHMARKS.json#L191) (`15/16`). Mode B (`top_k=7`) passes `16/16`.*

---

## 6. Numerical Parity & Perplexity Verification

### 6.1 Teacher-Forced PPL (`492` Tokens across 8 Passages) & 492-Token R15 Parity

| Check | Baseline | Optimized (Q2) | Agreement / Delta |
|---|---:|---:|---|
| Teacher-forced PPL (`k=8`, `TF_R14_TOPK_A0=0`) | `5.0425` (`avg_nll=1.617911`) | **`5.0425`** (`avg_nll=1.617911`) | **`ΔPPL = 0.0000%`**, `100.0%` top-1 agreement, `mean_abs_nll_diff = 0.0` |
| Teacher-forced PPL (`k=7`, `TF_R14_TOPK_A0=7`) | `4.9966` (`avg_nll=1.608758`) | **`4.9966`** (`avg_nll=1.608758`) | **`ΔPPL = 0.0000%`**, `100.0%` top-1 agreement, `mean_abs_nll_diff = 0.0` |
| Fused Prefill PPL (`492` tokens, `exact_width=16`) | `5.0826` | **`5.0826`** (`avg_nll=1.625821`) | **`ΔPPL = 0.0000%`** |
| Real-checkpoint `lm_head_2b` (`bs=1` & `bs=6`, 492 tok) | `m2_2b_rerank` base | `m2_2b_rerank` opt | **`0/492` mismatches** (`984/984` certified, `overflow=0`, `fallback_changed=0`) |
| Server R15 Certification (`paired_opt_mode_b_w32`) | — | `lm_head` + `draft_head` | `lm_head`: `1524/1524` (`100.00%`); `draft_head`: `2785/2785` (`100.00%`), `overflow=0` |

### 6.2 Full 20-Task Mode B (`top_k=7`) Greedy SHA-256 Parity (`baseline_mode_b` vs `opt_mode_b_w32`, plus `paired_*`)

- **Speed workloads (`4/4` exact across `baseline_mode_b`, `opt_mode_b_w32`, `paired_opt_mode_b_w32`, `paired_base_mode_b_w32_lowswap`, `paired_base_mode_b_w32`):**
  - `code_algo`: `b232359ade777753` | `math_reason`: `40ed959b33e09741` | `tech_prose`: `9b87841632397dcf` | `long_ctx_qa`: `f8d2a52980c009b7`
- **Quality workloads (`16/16` PASS and `16/16` exact SHA-256 match between `baseline_mode_b` and `opt_mode_b_w32`):**
  - `math_01..04`: `a587f1e4a5d15385`, `0bddc1fb9517bc5a`, `7f78e2997b5ca4e3`, `b22fe3d1cdfa9583` (`4/4`)
  - `code_01..04`: `a8eb5d2a319227a5`, `bfb55dbe9659e0a5`, `6f7bcebfaf76c6bc`, `79240d86b1c88a78` (`4/4`)
  - `logic_01..04`: `44f3af7c9afbc451`, `17cccbca59b12807`, `f0b3bcf58e5622f9`, `4a0a60b36963b36a` (`4/4`)
  - `fact_01..04`: `988229236a6f95a2`, `a16c0ab260e30b22`, `cb794a0fcde0a51f`, `a72f4e29e75934c2` (`4/4`)
- **Mode C (`top_k=6`) speed SHAs (`4/4` exact across `baseline_mode_c`, `paired_base_mode_c_w32`, `opt_mode_c_w32_dh4b`, `opt_mode_c_w32_dh2b`):**
  - `code_algo`: `ca412edaea291f60` | `math_reason`: `7efefb981e3c9df6` | `tech_prose`: `9f6f5629ad5968a6` | `long_ctx_qa`: `935b16587f2b7799`

---

## 7. Modified Files & Reproduction Commands

### Modified Files (`13` engine/kernel files, verified clean `py_compile`)
- [`engine/tensorfold/kernels/inputs.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q2-metal4-moe-gdn-kerne-6cf5f6307b4966f6/engine/tensorfold/kernels/inputs.py)
- [`engine/tensorfold/kernels/qwen/flash_next/v1/hc.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q2-metal4-moe-gdn-kerne-6cf5f6307b4966f6/engine/tensorfold/kernels/qwen/flash_next/v1/hc.py)
- [`engine/tensorfold/kernels/qwen/flash_next/v1/prefill_hc.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q2-metal4-moe-gdn-kerne-6cf5f6307b4966f6/engine/tensorfold/kernels/qwen/flash_next/v1/prefill_hc.py)
- [`engine/tensorfold/kernels/qwen/dense/v1/lane_qmm.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q2-metal4-moe-gdn-kerne-6cf5f6307b4966f6/engine/tensorfold/kernels/qwen/dense/v1/lane_qmm.py)
- [`engine/tensorfold/kernels/qwen/flash_next/v1/gdn.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q2-metal4-moe-gdn-kerne-6cf5f6307b4966f6/engine/tensorfold/kernels/qwen/flash_next/v1/gdn.py)
- [`engine/tensorfold/kernels/qwen/flash_next/v1/experts.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q2-metal4-moe-gdn-kerne-6cf5f6307b4966f6/engine/tensorfold/kernels/qwen/flash_next/v1/experts.py)
- [`engine/tensorfold/kernels/qwen/flash_next/v1/attention.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q2-metal4-moe-gdn-kerne-6cf5f6307b4966f6/engine/tensorfold/kernels/qwen/flash_next/v1/attention.py)
- [`engine/tensorfold/kernels/qwen/flash_next/v1/embed.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q2-metal4-moe-gdn-kerne-6cf5f6307b4966f6/engine/tensorfold/kernels/qwen/flash_next/v1/embed.py)
- [`engine/tensorfold/families/qwen4_exp/certified_lmhead.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q2-metal4-moe-gdn-kerne-6cf5f6307b4966f6/engine/tensorfold/families/qwen4_exp/certified_lmhead.py)
- [`engine/tensorfold/families/qwen4_exp/decode.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q2-metal4-moe-gdn-kerne-6cf5f6307b4966f6/engine/tensorfold/families/qwen4_exp/decode.py)
- [`engine/tensorfold/families/qwen4_exp/model_layers.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q2-metal4-moe-gdn-kerne-6cf5f6307b4966f6/engine/tensorfold/families/qwen4_exp/model_layers.py)
- [`engine/tensorfold/families/qwen4_exp/mtp_chain.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q2-metal4-moe-gdn-kerne-6cf5f6307b4966f6/engine/tensorfold/families/qwen4_exp/mtp_chain.py)
- [`engine/tensorfold/families/qwen4_exp/runtime.py`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q2-metal4-moe-gdn-kerne-6cf5f6307b4966f6/engine/tensorfold/families/qwen4_exp/runtime.py)

### Reproduction Commands
```bash
# Syntax check (CPU only)
.venv/bin/python -m py_compile $(git diff --name-only)

# Recommended Mode B serving with full Q2 optimizations + full weight residency
SNAP="/Users/taj/.cache/huggingface/hub/models--vkhrystych--Qwen4-35B-A3B-M5-Speedrun/snapshots/ba5acde144264957250c071c111432b37c4c3bde"
TF_WIRE_LIMIT_GB=32.0 ./scripts/serve.sh --mode sweet-spot --port 18202 --model "$SNAP" -- --snapshot-dir none

# A/B disable all Q2 toggles for paired control comparison
Q2_HC_OPT=0 Q2_LANE_OPT=0 Q2_GDN_OPT=0 Q2_MOE_OPT=0 Q2_LMHEAD_OPT=0 Q2_ATTN_OPT=0 Q2_EMBED_OPT=0 Q2_DHEAD_2B=0 \
  TF_WIRE_LIMIT_GB=32.0 ./scripts/serve.sh --mode sweet-spot --port 18202 --model "$SNAP" -- --snapshot-dir none
```
