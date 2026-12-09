# Track Q1: Qwen4-35B-A3B M5 Max MacBook Pro Baseline & Roofline Profiler

**Branch:** `q1-m5-bench-roofline`  
**Model:** `Qwen4-35B-A3B-M5-Speedrun` (2-bit ALS GPU PLE + R16 v3 MTP + R15 Certified Heads)  
**Checkpoint:** `/Users/taj/.cache/huggingface/hub/models--vkhrystych--Qwen4-35B-A3B-M5-Speedrun/snapshots/ba5acde144264957250c071c111432b37c4c3bde`  
**Report Date:** 2026-12-08

---

## 1. Executive Summary

- **Mode B (`--mode sweet-spot`, `top_k=7 alpha=0`):** **`245.35 tok/s`** overall decode (`240.86 tok/s` short-context avg, `281.15 tok/s` Math client / `283.22 tok/s` server), `3.268` tokens/round (`57.96%` draft acceptance), **`16/16`** quality pass (**`4/4` Engram factual recall**), **`3/3` exact SHA parity** vs serial `W=1`, **`4.9966` PPL** (`92.48%` top-1 agreement vs `top_k=8` ref `5.0425`), and **`28.767 GiB` (`30.888 GB`)** peak Metal memory.
- **Mode C (`--mode turbo`, `top_k=6 alpha=0`):** **`250.36 tok/s`** overall decode (`245.40 tok/s` short-context avg, **`298.24 tok/s` Math client / `300.69 tok/s` server**), `4,335.58 tok/s` 4K prefill (**`936.21 ms` TTFT**), `2.737` tokens/round (`57.69%` draft acceptance), **`15/16`** quality (`code_03` hits `max_tokens=512` mid-string literal), **`3/3` exact SHA parity**, **`5.1272` PPL** (`90.65%` top-1 agreement), and **`28.766 GiB` (`30.887 GB`)** peak Metal memory.
- **Live Metal 4 Bandwidth Calibration (`Mac17,6`):** Measured **`502.85 GB/s` median DRAM read** (`550.91 GB/s` peak vs `506.5 GB/s` spec), **`399.79 GB/s` median DRAM copy**, and **`1,973.53 GB/s` (`1.974 TB/s`) median SLC read** (`2,125.87 GB/s` peak on 16 MiB working set).
- **Per-Stage Roofline & Top Remaining Bottlenecks (`W=6` Mode B speculative round, vs `506.5 GB/s` DRAM floor):**
  - Across isolated unpipelined stages, a `W=6` round touches `3,847.50 MB` (`7.595 ms` DRAM floor @ `506.5 GB/s`) yet sums to `23.108 ms` (`15.513 ms` excess; `32.9%` aggregate DRAM utilization). Under live pipelined `FusedDecode` (`eval_every=1, cadence=3`), `full_40l_k7` overlaps dispatch across layers to hit `10.742 ms` (`-7.222 ms` hidden vs the `17.964 ms` isolated backbone sum), reconciling closely with the live unperturbed round average of `14.826 ms` (`10.742` backbone + `0.812` LM head + `2.958` MTP chain = `14.512 ms`, `0.314 ms` residual).
  - **Top 5 excess-millisecond bottlenecks (isolated `W=6` vs `506.5 GB/s` floor):**
    1. **`hc_81x` (81× HyperConnections):** `4.793 ms` vs `0.475 ms` floor -> **`4.318 ms` excess** (`50.18 GB/s`, **`9.9%` DRAM util**; `5.704 ms` / `7.6%` util at `W=1`).
    2. **`moe_40x_k7` (40× Routed+Shared MoE):** `6.676 ms` vs `3.848 ms` floor -> **`2.828 ms` excess** (`291.97 GB/s`, `57.6%` DRAM util; `1.978 ms/tok` — largest absolute stage).
    3. **`gdn_30x` (30× Gated DeltaNet):** `3.911 ms` vs `1.319 ms` floor -> **`2.592 ms` excess** (`170.80 GB/s`, `33.7%` DRAM util).
    4. **`mtp_chain_r1_x2.9` (~2.92× sequential MTP steps @ `1.013 ms` each):** `2.958 ms` vs `0.875 ms` floor -> **`2.083 ms` excess** (`149.86 GB/s`, `29.6%` DRAM util; `blk.40` alone is `0.640 ms` at `77.96 GB/s`).
    5. **`qsa_10x_128` (10× Sparse Attention):** `1.937 ms` vs `0.358 ms` floor -> **`1.579 ms` excess** (`93.64 GB/s`, `18.5%` DRAM util; grows to `2.376 ms` at `ctx=4096`).

---

## 2. Hardware, Software & Bandwidth Calibration

| Component | Measured Value |
| --- | --- |
| Machine / SoC | `Mac17,6` MacBook Pro — `Apple M5 Max` |
| CPU | `18` cores (`6` Super / PerfLevel0 + `12` PerfLevel1) |
| Unified Memory | `51,539,607,552` bytes (`48 GiB`) |
| Metal GPU | 40-core `applegpu_g17s` (Metal 4 `mpp::tensor_ops`) |
| Metal Limits | `max_recommended_working_set_size = 37.44 GiB` \| `max_buffer_length = 28.08 GiB` \| process wired cap `22.0 GiB` (`iogpu.wired_limit_mb=0`) |
| OS / Stack | `macOS 26.6.2 (25G83)` \| Python venv `/Users/taj/projs/qwen4-m5-speedrun/.venv` \| `mlx 0.32.3` \| `mlx-lm 0.32.2` \| `transformers 5.27.0` |
| DRAM Read (`512 MiB × 4 = 2.0 GiB`) | **`502.85 GB/s` median** (`4.271 ms`) \| **`550.91 GB/s` peak** (`3.898 ms`) vs `506.5 GB/s` reference (`99.3%`) |
| DRAM Copy (`256 MiB` R+W) | **`399.79 GB/s` median** (`1.343 ms`) \| **`413.53 GB/s` peak** |
| SLC Read (`16 MiB × 128 = 2.0 GiB`) | **`1,973.53 GB/s` (`1.974 TB/s`) median** (`1.088 ms`) \| **`2,125.87 GB/s` peak** (`1.010 ms`) |
| SLC Read (`32 MiB × 64 = 2.0 GiB`) | **`1,610.66 GB/s` median** (`1.333 ms`) \| **`1,673.26 GB/s` peak** (`1.283 ms`) |

---

## 3. Exact Checkpoint Byte Audit (`28.869 GB` / `26.886 GiB`)

Measured directly from safetensors headers (no weight loading required; `40` layers = `30` GDN + `10` QSA, `256` experts/layer, `base_top_k=8`, `1,966,080` bytes/expert):

| Weight Group | Exact Bytes | Decimal MB | Binary GiB | % of Checkpoint | Tensor Count | Residency Role under `TF_WIRE_LIMIT_GB=22.0` |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `moe_routed` | `20,132,659,200` | `20,132.659` | `18.750` | `69.74%` | `360` | Demand-paged hot expert slices + GPU buffers |
| `ple_table` | `6,400,143,640` | `6,400.144` | `5.961` | `22.17%` | `387` | 2-bit ALS GPU lookup tables across 40 layers |
| `gdn` | `633,584,640` | `633.585` | `0.590` | `2.19%` | `570` | 30× linear recurrence projections & conv/norm weights |
| `mtp` | `537,484,288` | `537.484` | `0.501` | `1.86%` | `74` | Dense `34.168 MB` (`34,167,808` B) + routed `503.316 MB` (`503,316,480` B) |
| `lm_head` | `317,849,600` | `317.850` | `0.296` | `1.10%` | `3` | R15 `m2_2b_rerank` (`V=248,320`) |
| `embed_tokens` | `317,849,600` | `317.850` | `0.296` | `1.10%` | `3` | Token embedding gather (`2560 × V`) |
| `hc` | `216,629,248` | `216.629` | `0.202` | `0.75%` | `807` | 81× HyperConnections residual/branch projections & norms |
| `qsa` | `178,616,320` | `178.616` | `0.166` | `0.62%` | `190` | 10× Sparse Attention (`Q/K/V/O` + indexer weights) |
| `moe_shared_router` | `120,750,080` | `120.750` | `0.112` | `0.42%` | `440` | 40× router gates + always-active shared experts |
| `ple_proj` | `13,271,040` | `13.271` | `0.012` | `0.05%` | `10` | Per-layer embedding down/up projections |
| **Total Checkpoint** | **`28,868,837,656`** | **`28,868.838`** | **`26.886`** | **`100.00%`** | **`2,844`** | **`22.0 GiB` wired; `~4.89 GiB` active weights + KV/scratch unwired on 48 GiB host** |

> [!NOTE]
> Because `26.886 GiB` of weights + `~1.88 GiB` runtime Metal buffers (`28.767 GiB` peak Metal) exceed the `22.0 GiB` wiring limit (`~6.77 GiB` peak unwired), M5 Max performance is sensitive to concurrent host memory/I/O pressure. During an earlier background `rustc` compilation run, Mode C dropped to `178.11 tok/s` (`22.6–30.7 ms/round`) before recovering cleanly to **`250.36 tok/s`** (`10.8–12.3 ms/round`) once host contention cleared.

---

## 4. End-to-End Baseline Benchmarks (`Mac17,6` M5 Max vs Mac Studio Ref)

### 4.1 Speed, Quality, Parity & PPL Comparison

| Metric | Mode B (`sweet-spot`, `top_k=7 α=0`) | Mode C (`turbo`, `top_k=6 α=0`) | Mac Studio `macOS 27.0` Ref (`README.md`) |
| --- | --- | --- | --- |
| **Overall Decode Avg (4 workloads)** | **`245.35 tok/s`** | **`250.36 tok/s`** (`+2.04%`) | `268.21` (B) / `294.66` (C) |
| **Short-Context Decode Avg (`code, math, prose`)** | **`240.86 tok/s`** | **`245.40 tok/s`** | — |
| `code_algo` (73 → 256 tok) | `262.29 tok/s` (`tf=264.18`, `ttft=76.72ms`, `tpr=3.879`, `acc=0.6451`) | `255.04 tok/s` (`tf=257.10`, `ttft=67.61ms`, `tpr=2.813`, `acc=0.6891`) | — |
| `math_reason` (69 → 256 tok) | `281.15 tok/s` (`tf=283.22`, `ttft=71.17ms`, `tpr=4.063`, `acc=0.6957`) | **`298.24 tok/s`** (`tf=300.69`, `ttft=66.18ms`, `tpr=3.459`, `acc=0.6285`) | — |
| `tech_prose` (70 → 256 tok) | `179.14 tok/s` (`tf=180.51`, `ttft=72.85ms`, `tpr=2.246`, `acc=0.4080`) | `182.92 tok/s` (`tf=184.77`, `ttft=66.73ms`, `tpr=2.032`, `acc=0.4495`) | — |
| `long_ctx_qa` (4,059 → 160 tok) | `258.82 tok/s` (`tf=260.42`, `tpr=3.902`, `acc=0.6243`) | **`265.22 tok/s`** (`tf=266.61`, `tpr=3.333`, `acc=0.5522`) | — |
| **Short-Context Avg TTFT** | `73.58 ms` (`951.5–969.5 tok/s`) | `66.84 ms` (`1,042.6–1,079.7 tok/s`) | — |
| **4K Prefill (`long_ctx_qa`, 4,059 tok, `cached=0`)** | `2,045.36 tok/s` (`1,984.49 ms` TTFT, cold JIT) | **`4,335.58 tok/s`** (**`936.21 ms` TTFT**, warm shaders) | — |
| **2nd 4K Prefill (`logic_04`, 3,989 tok, server log)** | `~3,439 tok/s` (`1.16s` prefill, `1.17s` TTFT) | `~3,728 tok/s` (`1.07s` prefill, `1.08s` TTFT) | — |
| **Speculative Tokens / Round (`avg`)** | `3.268` (`57.96%` acceptance) | `2.737` (`57.69%` acceptance) | — |
| **16-Task Verifiable Quality** | **`16/16` (100%)** (`4/4` all categories) | `15/16` (`math 4/4, code 3/4, logic 4/4, engram 4/4`) | `16/16` (B) / `16/16` (C) |
| **Engram Factual Recall (`fact_01..fact_04`)** | **`4/4`** (`117.87–209.30 tok/s`) | **`4/4`** (`138.14–171.40 tok/s`) | `4/4` |
| **Greedy Spec vs Serial (`W=1`) Parity** | **`3/3` exact SHA matches** (`173.1–245.5` vs `100.3–103.7 tok/s`) | **`3/3` exact SHA matches** (`213.8–221.1` vs `94.1–113.3 tok/s`) | — |
| **492-Token PPL (8 passages)** | **`4.9966`** (`-0.0459` vs `k=8` ref `5.0425`; `92.48%` top-1 agree) | `5.1272` (`+0.0847` vs `k=8` ref `5.0425`; `90.65%` top-1 agree) | `4.997` (B) / `5.127` (C) |
| **Peak Metal Memory (`post_suite`)** | `28.767 GiB` (`30.888 GB`), active `28.644 GiB` (`30.756 GB`) | `28.766 GiB` (`30.887 GB`), active `28.644 GiB` (`30.756 GB`) | — |
| **Startup Load Time** | `105.61 s` | `95.60 s` | — |

### 4.2 Mode B vs Mode C Notes & Quality Details

- **Why Mode C `code_03` (`15/16`) failed identically across both runs:** In Mode C (`top_k=6`), `code_03` (`k-th smallest`) generated a longer prefix/docstring and hit `max_tokens=512` (`finish=length`) inside `raise IndexError(f"k-th smallest does not exist` (`SyntaxError` on truncation), whereas Mode B (`top_k=7`) completed cleanly at `440` tokens (`finish=stop`).
- **492-Token PPL Reference Comparison (`bench/mlx_ppl.py`):**
  - `top_k=8` (`topk_a0=0` ref): `ppl=5.0425`, `avg_nll=1.617911`, `eval_seconds=11.22 s`, `active=26.543 GiB (28.501 GB)`, `peak=26.960 GiB (28.948 GB)`.
  - Mode B (`topk_a0=7`): `ppl=4.9966`, `avg_nll=1.608758`, `top1_agreement_pct=92.48%`, `mean_abs_nll_diff=0.19294`, `eval_seconds=10.07 s`, `peak=26.959 GiB (28.947 GB)`.
  - Mode C (`topk_a0=6`): `ppl=5.1272`, `avg_nll=1.634554`, `top1_agreement_pct=90.65%`, `mean_abs_nll_diff=0.27796`, `eval_seconds=10.11 s`, `peak=26.937 GiB (28.923 GB)`.
- **R15 Head Certification Logs (`q1_mode_*.server.log`):** Both modes achieved **`100.00%` certified rows, `0` overflows, and `0` fallback changes** across all requests (`5,159 / 5,159` `lm_head` + `8,727 / 8,727` `draft_head` in Mode B; `5,116 / 5,116` + `7,381 / 7,381` in Mode C).
- **Mac17,6 (`macOS 26.6.2`) vs Mac Studio (`macOS 27.0`):** On `Mac17,6` (48 GiB laptop), Mode C's per-round latency drops (`10.8–12.3 ms/round` vs `12.3–14.7 ms/round` in Mode B), lifting `math_reason` above `300 tok/s` (`300.69` server) and raising overall decode to `250.36 tok/s`, though Mode C's lower `tpr` (`2.737` vs `3.268`) narrows the end-to-end margin (`+2.04%` vs `+9.86%` on Studio).

---

## 5. Per-Stage Metal 4 Roofline Breakdown

### 5.1 Ranked Speculative Round (`W=6`, Mode B `top_k=7`) vs `506.5 GB/s` DRAM Floor

Unpipelined isolated stage timings (plus `2.92` sequential `R=1` MTP chain steps) compared against the `506.5 GB/s` theoretical DRAM floor (`live DRAM = 502.85 GB/s`), amortized by the live unperturbed Mode B throughput of `3.375 tok/round` (`14.826 ms` mean round in `profile_live_rounds`):

| Rank (Excess) | Stage | Active MB | Measured (ms) | `506.5 GB/s` Floor (ms) | Achieved BW (`GB/s`) | `506.5` Util (%) | Excess vs Floor (ms) | Share of Excess | Amortized `ms/tok` |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | `hc_81x` | `240.52` | **`4.793`** | `0.475` | `50.18` | **`9.9%`** | **`4.318`** | **`27.8%`** | `1.420` |
| **2** | `moe_40x_k7` | `1,949.20` | **`6.676`** | `3.848` | `291.97` | `57.6%` | **`2.828`** | `18.2%` | **`1.978`** |
| **3** | `gdn_30x` | `667.99` | **`3.911`** | `1.319` | `170.80` | `33.7%` | **`2.592`** | `16.7%` | `1.159` |
| **4** | `mtp_chain_r1_x2.9` | `443.27` | **`2.958`** | `0.875` | `149.86` | `29.6%` | **`2.083`** | `13.4%` | `0.876` |
| **5** | `qsa_10x_128` | `181.38` | **`1.937`** | `0.358` | `93.64` | `18.5%` | **`1.579`** | `10.2%` | `0.574` |
| **6** | `mtp_speculate_w6` | `223.38` | **`1.374`** | `0.441` | `162.57` | `32.1%` | **`0.933`** | `6.0%` | `0.407` |
| **7** | `lm_head_r15` | `128.37` | **`0.812`** | `0.253` | `158.10` | `31.2%` | **`0.559`** | `3.6%` | `0.241` |
| **8** | `ple_layer2` | `13.28` | **`0.422`** | `0.026` | `31.46` | `6.2%` | **`0.396`** | `2.6%` | `0.125` |
| **9** | `embed` | `0.11` | **`0.225`** | `0.000` | `0.47` | `0.1%` | **`0.225`** | `1.5%` | `0.067` |
| — | **Sum (Unpipelined Stages)** | **`3,847.50`** | **`23.108`** | **`7.595`** | `166.50` | `32.9%` | **`15.513`** | `100.0%` | `6.847` |

**Sub-Stage & Context Breakdowns (`W=1` and `W=6`):**
- **Pipelined `FusedDecode` vs Isolated Backbone (`W=6`):** `sum_isolated_backbone_k7 = 17.964 ms` (`embed + ple + hc_81x + gdn_30x + qsa_10x_128 + moe_40x_k7`) vs **`full_40l_k7 = 10.742 ms`** (`min=10.520 ms`) — pipelined `eval_every=1, cadence=3` hides **`7.222 ms`** of inter-layer dispatch/barrier overhead! Adding `lm_head_r15` (`0.812 ms`) + `est_mtp_chain_ms` (`2.958 ms`) yields **`14.512 ms`** vs the unperturbed live round mean **`14.826 ms`** (`0.314 ms` residual for host overlap/keep-rows).
- **Mode C (`k=6`) vs Mode B (`k=7`) Backbone (`W=6`):** `moe_40x_k6 = 6.152 ms` (`1,707.77 MB`, `277.60 GB/s`) saves `0.524 ms` isolated; pipelined `full_40l_k6 = 10.069 ms` (`min=9.564 ms`) saves **`0.673 ms`** per verification forward vs `full_40l_k7 = 10.742 ms`.
- **Single-Step MTP Breakdown (`R=1`):** Total `1.013 ms` (`151.80 MB`, `149.86 GB/s`, `29.6%` util, `0.713 ms` excess) splits into **`mtp_blk40 = 0.640 ms`** (`49.90 MB`, `77.96 GB/s`, **`15.4%` util**) and **`mtp_draft_head (m1_4b, V=79,616) = 0.377 ms`** (`101.91 MB`, **`270.31 GB/s`, `53.4%` util**).
- **GDN Projections vs Recurrent Scan (`30x`):** At `W=1`, projections take `2.410 ms` and full GDN (`wm=1`) `2.907 ms` (`+0.497 ms` scan/conv/norm). At `W=6`, projections take `2.879 ms` and full GDN (`wm=0` / `wm=1`) `3.911 ms` / `4.073 ms` (`+1.032–1.194 ms` scan/conv/norm).
- **QSA Context Scaling (`10x`):**
  - `W=1`: `qsa_proj_10x = 0.711 ms`, `ctx=128 = 1.385 ms` (`181.26 MB`, `130.87 GB/s`), `ctx=4096 = 1.735 ms` (`223.20 MB`, `128.65 GB/s`, `+0.350 ms`).
  - `W=6`: `qsa_proj_10x = 1.186 ms`, `ctx=128 = 1.937 ms` (`181.38 MB`, `93.64 GB/s`), `ctx=4096 = 2.376 ms` (`223.32 MB`, `93.99 GB/s`, `+0.439 ms`).
- **LM Head R15 vs Stock:** At `W=1`, `lm_head_r15` (`0.595 ms`, `127.76 MB`, `214.72 GB/s`) is **`1.44×` faster** than `lm_head_stock` (`0.854 ms`). At `W=6`, `0.812 ms` vs `0.947 ms`. At `W=16`, `lm_head_stock` (`0.901 ms`) overtakes `lm_head_r15` (`1.216 ms`).

### 5.2 Serial `W=1` Ranked Breakdown (Mode B `top_k=7`)

| Rank | Stage (`W=1`) | Active MB | Measured (ms) | `506.5 GB/s` Floor (ms) | Achieved BW (`GB/s`) | `506.5` Util (%) | Excess vs Floor (ms) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `hc_81x` | `220.61` | `5.704` | `0.436` | `38.68` | `7.6%` | **`5.268`** (`44.6%`) |
| 2 | `moe_40x_k7` | `671.25` | `3.836` | `1.325` | `174.99` | `34.5%` | **`2.511`** (`21.3%`) |
| 3 | `gdn_30x` | `699.45` | `2.907` | `1.381` | `240.61` | `47.5%` | **`1.526`** (`12.9%`) |
| 4 | `qsa_10x_128` | `181.26` | `1.385` | `0.358` | `130.87` | `25.8%` | **`1.027`** (`8.7%`) |
| 5 | `mtp_1step_w` | `151.80` | `1.013` | `0.300` | `149.86` | `29.6%` | **`0.713`** (`6.0%`) |
| 6 | `lm_head_r15` | `127.76` | `0.595` | `0.252` | `214.72` | `42.4%` | **`0.343`** (`2.9%`) |
| 7 | `ple_layer2` | `13.27` | `0.272` | `0.026` | `48.79` | `9.6%` | **`0.246`** (`2.1%`) |
| 8 | `embed` | `0.02` | `0.177` | `0.000` | `0.10` | `0.0%` | **`0.177`** (`1.5%`) |
| — | **Sum (`W=1` unpipelined)** | **`2,065.42`** | **`15.889`** | **`4.078`** | `129.99` | `25.7%` | **`11.811`** |

*(Pipelined `full_40l_k7` at `W=1`: **`8.424 ms`** median / `7.958 ms` min vs `14.281 ms` isolated backbone sum; pure `eval_every=0` Python graph build = `3.993 ms`.)*

---

## 6. Window-Scaling Roofline (`W=1..16`) & Empirical Expert Coalescing `U(W, k)`

Speculative batch verification (`W≈5–6`) exploits expert skew across real prompt tokens: **empirical unique experts per layer are `~44%` fewer than a uniform routing baseline at `W=4..8` (`~61%` fewer at `W=16`)**, lifting MoE DRAM efficiency from `34.5%` (`W=1`) to **`63.8%` (`W=8`)** while sub-linearly scaling total 40-layer forward time:

| `W` | Empirical `U(W, k=7)` / Uniform (`Reuse %`, `[Min-Max]`) | Empirical `U(W, k=6)` / Uniform (`Reuse %`) | Empirical `U(W, k=8)` / Uniform (`Reuse %`) | `full_40l_k7` (ms) | `full_40l_k6` (ms) | `moe_40x_k7` (ms, `GB/s`) | `moe_40x_k6` (ms, `GB/s`) | `mtp_full_w` (ms) |
| ---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **1** | `7.00 / 7.00` (`0.0%`, `[7-7]`) | `6.00 / 6.00` (`0.0%`) | `8.00 / 8.00` (`0.0%`) | `8.424` | `8.778` | `3.836` (`174.99`) | `4.835` (`122.57`) | `1.013` |
| **2** | `10.57 / 13.81` (`24.5%`, `[8-14]`) | `9.10 / 11.86` (`24.2%`) | `12.07 / 15.75` (`24.5%`) | `8.660` | `7.739` | `4.417` (`215.53`) | `4.048` (`206.62`) | `1.090` |
| **4** | `15.93 / 26.87` (`43.1%`, `[11-24]`) | `13.68 / 23.17` (`43.0%`) | `18.07 / 30.53` (`43.5%`) | `10.086` | `10.454` | `5.254` (`261.43`) | `4.897` (`244.35`) | `1.236` |
| **6** | **`23.25 / 39.23` (`44.6%`, `[15-37]`)** | **`20.18 / 33.96` (`44.0%`)** | **`26.50 / 44.40` (`44.8%`)** | **`10.742`** | **`10.069`** | **`6.676` (`291.97`)** | **`6.152` (`277.60`)** | **`1.374`** |
| **8** | `30.75 / 50.92` (`45.1%`, `[19-50]`) | `26.73 / 44.24` (`44.3%`) | `34.73 / 57.42` (`45.7%`) | `12.097` | `10.948` | `7.859` (`323.07`) | `7.124` (`312.03`) | `1.475` |
| **16** | `43.52 / 91.72` (`61.1%`, `[28-84]`) | `38.12 / 80.84` (`60.3%`) | `48.67 / 101.96` (`62.0%`) | `18.054` | `17.298` | `11.184` (`316.82`) | `10.522` (`296.39`) | `1.624` |

*(Isolated `live_rounds` telemetry note: unperturbed Mode B `profile_live_rounds` averaged `231.98 tok/s` / `14.826 ms/round` / `tpr=3.375` / `mean_verify_rows=4.92`; synchronized debug probing `phase_synced` intentionally inserts hard `mx.synchronize()` barriers every sub-phase, breaking MLX overlap and yielding `host_overlap_prep=0.451–0.958 ms` and `keep_rows=0.091–0.279 ms`.)*

---

## 7. Top Actionable Optimization Targets on M5 Max (`macOS 26.6.2`)

1. **Fuse `hc_81x` HyperConnections (`4.318 ms` excess @ `W=6`, `5.268 ms` @ `W=1`, `7.6%–9.9%` DRAM util):** `240.52 MB` at `506.5 GB/s` requires only `0.475 ms`, yet takes `4.793 ms` because each layer executes multiple small Metal kernel launches (`pre_attn`, `post_res`, `RMSNorm`, stream mix) reading/writing intermediates repeatedly. Fusing `hc` pre-norm + residual mix into producer/consumer Metal kernels (and keeping `x_streams` in registers/SLC at `1.974 TB/s`) unlocks up to `~3–4 ms/round`.
2. **Optimize `moe_40x` Active Bandwidth & Speculative Acceptance (`2.828 ms` excess, `1.978 ms/tok`):** `moe_40x_k7` is the single largest absolute stage (`6.676 ms`), reaching `291.97 GB/s` (`57.6%` DRAM util) at `W=6` and `323.07 GB/s` at `W=8`. Closing the gap toward `400+ GB/s` via Metal 4 `mpp::tensor_ops` / `gather_qmm` vectorization + adaptive `top_k` recovers `~1–2 ms/round` without Mode C's `tpr` loss (`2.737` vs `3.268`).
3. **Accelerate `gdn_30x` Linear Recurrence & Projections (`2.592 ms` excess @ `W=6`, `33.7%` DRAM util):** `gdn_proj_30x` (`2.879 ms`) + recurrent scan/conv (`1.032 ms` delta to `3.911 ms`) achieve only `170.80 GB/s` across `667.99 MB`. Merging QKV/gate projections or fusing `conv + delta-rule state update + output gate` targets `~1.5–2.0 ms/round`.
4. **Shorten or Overlap `mtp_chain_r1` + `blk.40` (`2.083 ms` excess):** Each sequential draft step costs `1.013 ms` (`0.640 ms` in `mtp_blk40` at only `15.4%` DRAM util + `0.377 ms` `draft_head`). Quantizing/fusing `blk.40` (or pipelining/confidence-gating draft depth on `tech_prose` where `acc=0.408–0.450`) saves `~1–1.5 ms/round`.
5. **Tighten `qsa_10x` Kernel Efficiency (`1.579 ms` excess @ `ctx=128`, `18.5%` util; `2.376 ms` @ `ctx=4096`):** Only `93.64 GB/s` achieved across `181.38 MB` at `W=6`. Fusing `attn_prep` (RMSNorm + RoPE + indexer gather) into attention/QMM cuts dispatch latency.
6. **48 GiB Weight Wiring & Page Residency Sensitivity:** `TF_WIRE_LIMIT_GB=22.0` leaves `~4.89 GiB` of weights + working buffers unwired, causing `50–75 tok/s` degradation under host RAM/I/O contention. Tuning `TF_WIRE_LIMIT_GB` safely within the `37.44 GiB` working-set cap (or dynamically pruning unused tables) stabilizes laptop performance.

---

## 8. Reproducibility & Test Verification

All benchmarks automatically acquire and immediately release `/tmp/m5_gpu_bench.lock` around GPU execution:

```bash
# 1. CPU unit tests (safetensors audit math, roofline metrics, unique expert estimator, lock helper)
.venv/bin/python bench/test_q1_roofline.py

# 2. Full Q1 suite (Phase 1 Mode B, Phase 2 Mode C, Phase 3 492-tok PPL, Phase 4 Roofline Profiler)
./bench/run_q1_baseline.sh

# Or run an individual phase (e.g., Mode C turbo or Roofline Profiler only):
./bench/run_q1_baseline.sh --phase 2
./bench/run_q1_baseline.sh --phase 4
```

Saved reproducible JSON artifacts in [`results/`](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q1-m5-bench-roofline-1e66b139e27bb9cb/results):
- [results/q1_mode_b_sweet_spot.json](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q1-m5-bench-roofline-1e66b139e27bb9cb/results/q1_mode_b_sweet_spot.json)
- [results/q1_mode_c_turbo.json](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q1-m5-bench-roofline-1e66b139e27bb9cb/results/q1_mode_c_turbo.json)
- [results/q1_ppl_topk8_ref.json](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q1-m5-bench-roofline-1e66b139e27bb9cb/results/q1_ppl_topk8_ref.json)
- [results/q1_ppl_mode_b.json](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q1-m5-bench-roofline-1e66b139e27bb9cb/results/q1_ppl_mode_b.json)
- [results/q1_ppl_mode_c.json](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q1-m5-bench-roofline-1e66b139e27bb9cb/results/q1_ppl_mode_c.json)
- [results/q1_roofline_m5_mbp.json](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q1-m5-bench-roofline-1e66b139e27bb9cb/results/q1_roofline_m5_mbp.json)
