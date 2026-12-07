# Qwen4-35B-A3B Speedrun on Apple M5 Max (48 GB): Technical Research Report (`R01`–`R20`)

This report documents the complete 20-researcher optimization campaign on `Qwen4-35B-A3B` (56.38B total parameters, 3B active MoE, 14.08 GB Engram/PLE n-gram table, built-in `blk.40` MTP head) running on a single **Apple Mac Studio (`Mac17,14`, Apple M5 Max, 18 CPU cores, 40 GPU cores, Metal 4 `mpp::tensor_ops`, 48 GB unified memory, 506.5 GB/s sustained DRAM)**.

---

## 1. Benchmark Methodology

Every tier and experiment was evaluated under an exclusive POSIX GPU lock (`bench/gpu_lock.py`) using identical deterministic decoding (`temperature=0.0`) on:

1. **4-Workload Speed Suite (`bench/eval_suite.py`):**
   - `code_algo` — Algorithmic Python code generation
   - `math_reason` — Multi-step mathematical reasoning
   - `tech_prose` — Technical prose / architectural explanation
   - `long_ctx_qa` — 4K-token long-context retrieval & synthesis (measuring both 4K prefill throughput / TTFT and decode tok/s)
2. **16 Automated Verifiable Quality Tasks (`bench/eval_suite.py`):**
   - `4 Math` (exact numeric verification)
   - `4 Executable Python Unit Tests` (sandboxed subprocess execution against assertion suites)
   - `4 Logic / 4K Needle-in-a-Haystack` (exact answer checks)
   - `4 Engram Factual Recall` (specifically probing the 160M×128 PLE n-gram memory table; zeroing PLE drops this from `4/4 → 0/4`)
3. **Exact Teacher-Forced Perplexity (`bench/mlx_ppl.py`):**
   - 492 tokens across 8 diverse passages (reference 4-bit g32 MLX baseline: **`PPL = 5.0977`**).

---

## 2. Full Progression Across Tiers (`0`–`8`)

| Tier & Config | Avg Decode | vs USB | Code | Math | Prose | 4K Long-Ctx | 4K Prefill (TTFT) | Peak | 16-Task Quality | Engram | Teacher-Forced PPL |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| **0. Untouched Baseline (USB GGUF)** — `llama-server` 2.86.0 | **91.37 tok/s** | `1.00×` | 90.5 | 92.4 | 90.3 | 92.3 | 1,830 *(2,228 ms)* | 92.4 | — | — | — |
| **1. NVMe Baseline (`llama-server`)** — Internal APFS NVMe | **99.22 tok/s** | `1.09×` | 99.8 | 99.8 | 99.6 | 97.7 | 2,024 *(2,011 ms)* | 100.0 | **15/16** | **4/4** | — |
| **2. Best `llama-server` (R02 + R03)** — `--spec-type draft-mtp -n 1 -b 4096` | **116.80 tok/s** | `1.28×` | 117.0 | 121.7 | 109.3 | 119.1 | 2,150 *(1,894 ms)* | 124.5 | **15/16** | **4/4** | — |
| **3. Stock MLX `tensorfold` (R04)** — GGUF→MLX 4b-g32 w/ `perm32` | **157.65 tok/s** *(153.5 cold)* | `1.73×` | 161.2 | 185.7 | 137.3 | 146.4 | 3,045 *(1,333 ms)* | 208.7 | **16/16** | **4/4** | **5.0977** *(ref)* |
| **4. 7-Researcher Pure-Kernel Stack** — R06+R07+R08+R09+R10+R15+R19 | **189.75 tok/s** | `2.08×` | 195.8 | 194.0 | 149.7 | 219.5 | 4,205 *(965 ms)* | 230.2 | **16/16** | **4/4** | **5.0977** *(0.00%)* |
| **5. Mode A — 100% Pure Lossless** — 7 Kernels + R16 v3 MTP | **257.83 tok/s** | **`2.82×`** | **252.0** | **294.1** | **181.3** | **303.8** | **4,548 *(892 ms)*** | **318.1** | **16/16** | **4/4** | **5.0977** *(0.00%)* |
| **6. + R12 2-Bit ALS GPU PLE** — 28.87 GB GPU-resident, `top_k=8` | **259.77 tok/s** | **`2.84×`** | **255.8** | **301.2** | **178.0** | **304.2** | **4,339 *(936 ms)*** | **326.4** | **16/16** | **4/4** | **5.0425** *(-1.08%!)* |
| **7. Mode B — Sweet-Spot** — + R14 `top_k=7 (α=0)` | **268.21 tok/s** | **`2.94×`** | **280.5** | **312.2** | **199.7** | **280.5** | **4,474 *(907 ms)*** | **339.1** | **16/16** | **4/4** | **4.9966** *(-1.98%!)* |
| **8. Mode C — Max-Speed Turbo** — + R14 `top_k=6 (α=0)` | **294.66 tok/s** | **`3.22×`** | **309.1** | **334.0** | **193.9** | **341.6** | **4,849 *(837 ms)*** | **354.0** | **15/16** | **4/4** | **5.1272** *(+0.58%)* |

---

## 3. Researcher-by-Researcher Breakdown (`R01`–`R20`)

### Wave 1 — Foundation, Storage, `llama.cpp`, and GGUF→MLX (`R01`–`R05`)
- **R01 (Storage & PLE Placement):** Moving the 36.08 GB GGUF from external USB to internal NVMe raised `llama-server` from `91.37 → 99.22 tok/s`. Forcing the 14 GB PLE table onto Metal GPU in `llama.cpp` regressed speed `-8.6%` (`90.67 tok/s`) due to exceeding the 37.44 GiB Metal working-set ceiling.
- **R02 (`llama.cpp` Built-in MTP Speculative Decoding):** `--spec-type draft-mtp --spec-draft-n-max 1` hit **118.65 tok/s** (`+19.6%`). Higher draft depths (`n >= 3`) degraded due to paying 417 MB of `lm_head` bandwidth per draft token without shortlist/two-stage acceleration.
- **R03 (`llama.cpp` Runtime / KV / Batch):** `-b 4096 -ub 4096` boosted 4K prefill `2,024 → 2,477 tok/s` (`+22.4%`). Quantizing KV cache to `Q8_0`/`Q4_0` regressed decode `-6.4%..-7.6%` because Qwen4's 10 sparse attention layers only consume ~42 MB of KV cache at 8K context.
- **R04 (Exact GGUF→MLX 4-bit g32 Converter):** Discovered and fixed the GDN value-head permutation mismatch between `llama.cpp` (`[2, 16]` tiled) and HF/MLX/`tensorfold` (`[16, 2]` interleaved) via `perm32 = np.arange(32).reshape(2, 16).T.reshape(32)`. Unlocked `153.46 tok/s` cold / `157.65 tok/s` warm (`+55%` over NVMe `llama.cpp`) with **16/16 quality** and `PPL = 5.0977`.
- **R05 (GGUF C++ Surgical Re-Quantization):** Tested re-quantizing Q6_K tensors to Q4_K (`101.83 tok/s`, slight PPL rise), Q4_0 (`106.58`, degraded), and MXFP4 (`104.51`, degraded). Confirmed MLX + Metal 4 was vastly higher leverage than GGUF quantization tweaks.

### Wave 2 — Custom Metal 4 Kernels, Compression, Routing & Distillation (`R06`–`R20`)
- **R06 (Tile-Outer Hardware-Coalesced MoE):** Reordered Metal grid axes in `experts.py` so expert row-tiles (`~40 KB`) stay outermost, allowing M5 Max's L2/SLC to coalesce duplicate experts across speculative windows (`W=1..16`). Cut marginal row cost by `-20%` (`W=16`: `24.68 → 19.56 ms`), `0.00e+00` bit-exact -> **187.46 tok/s** standalone.
- **R07 (Zero-Write GDN + M5 `mpp::tensor_ops` 81× HC + `lane_qmm`):** Eliminated speculative GDN checkpoint writes, compacted GDN recurrent state to FP16 (`-54%..-63%` GDN time), accelerated 81× HyperConnections via Metal 4 `mpp::tensor_ops` (`-37.4%`), and added fused-XSUM + `HALF_ROWS` `lane_qmm` + fused PLE gate/conv -> **190.91 tok/s** standalone.
- **R08 (Compiled C/GCD Host PLE `libfast_ple.dylib`):** Direct-pointer mmap gather + 65K SLC-resident bf16 cache cut Host PLE lookup from `103–651 µs → 7.5 µs` and 4K prefill gather **37.1×** (`16.3 ms → 0.44 ms`). Note: `mlock(12.8 GB)` caused a `3.5×` prefill crash and was rejected -> **178.59 tok/s** standalone.
- **R09 (Fast MTP `qmv` + Adaptive Depth):** Replaced slow draft projections with native `qmv` + fused `argmax_prob`, cutting `mtp_step_ms` from `1.192 → 0.471–0.734 ms` -> **179.77 tok/s** standalone.
- **R10 (MTP-Anchored Hybrid N-Gram Drafting):** Combined MTP drafts with zero-overhead prompt/history n-gram continuations overlapped with GPU execution -> `-11.9%` rounds, `0%` prose regression, **183.29 tok/s** standalone (`199.25` quiet).
- **R11 (Mixed-Bit Hessian AWQ + 3-Bit Metal):** Built Hessian-weighted AWQ mixed-bit checkpoints (`A3`: `-17%` linear DRAM, `PPL 5.138`) and 3-bit Metal kernels (`B5` GPU PLE: `189.72 tok/s`, `14/16`). Provided key insight that uniform 4-bit + `R16`/`R14`/`R12` beats mixed 3-bit on both quality and stacked speed.
- **R12 (2-Bit ALS PLE Compression + Zero-Copy GPU Residency):** Proved all 160M rows of PLE are isotropic Gaussian (`kurtosis = 3.019`, effective rank `127.69/128`, ruling out SVD). Built a 23.6-second multi-threaded C Alternating Least Squares 2-bit `g64` quantizer (`+1.82 dB` SQNR over min-max), halving PLE from `12.80 → 6.40 GB`, bringing total model size to `28.87 GB` (under the `30.15 GB` Metal working-set threshold) so the entire 56.38B model sits in GPU VRAM (`16/16`, `12/12` extended obscure facts, **`PPL = 5.0425`, -1.08% better than 4-bit**).
- **R13 (MoE Hot/Cold Expert Reordering & Router Quant):** Explored expert ordering & cache locality (`167.90 tok/s`, `16/16`), later superseded by `R06`'s bit-exact tile-outer coalescing.
- **R14 (Unrenormalized `α=0` Orthogonal MoE Projection):** Proved Qwen4's top-8 routed experts are nearly orthogonal (`cos ≈ 0`); standard L1 renormalization (`α=1`) inflates kept expert magnitudes by `+21%..+59%` and explodes PPL `+11.04%` (`5.6605`). Keeping original top-8 weights unrenormalized (`α=0`) yields `PPL = 4.9966` (`-1.98%`!) at `top_k=7` and `PPL = 5.1272` (`+0.58%`) at `top_k=6` with zero fine-tuning.
- **R15 (Exact Two-Stage 2-Bit Lloyd-Max LM Head):** Quantized the 248K×2048 LM head to 2-bit Lloyd-Max (`{-7,-2,+2,+7}`, `127.6 MB`, `-60%` DRAM) followed by exact 4-bit `g32` top-96 verification (`4,581/4,581` live rows certified exact, `0` fallbacks; exact full head used for `temperature > 0`) -> **183.50 tok/s** standalone, 21/21 bit-exact SHAs.
- **R16 (2-Minute Lossless Multi-Step MTP Self-Distillation):** Fine-tuned ONLY the 52.01M dense params in `mtp.*` via exact parallel shifted-attention `K=5` BPTT + pure forward KL + L2-SP + STE 4-bit QAT on 264 disjoint self-generated trajectories. Conditional acceptance at `k=1..6` jumped from `85/55/33/23/8%` to **`86.2/79.2/76.1/78.4/75.0/70.7%`**, more than doubling `K=6` expected yield (`1.552 → 3.223`, `+107.7%`). Swapping shard 9 alone jumped stock `tensorfold` from `153.5 → 203.0 tok/s` (`0.00%` PPL delta, 21/21 exact SHAs).
- **R17 (Parallel Medusa / DFlash / EAGLE Drafters):** Trained fresh lightweight parallel drafters (`0.27–0.90 ms/step`, max `177.38 tok/s`). Demonstrated that self-distilling Qwen4's own full pretrained `blk.40` transformer MTP layer (`R16`) decisively outperforms newly initialized parallel heads.
- **R18 (Zero-Overhead KL-Distillation Recovery):** Trained KL-recovered `3b-g64 L36 k=7` (`29.8 GB`, `193.27 tok/s` stock, `16/16`, **`PPL = 4.9110`, -3.66%**) and `4b k=5` (`186.47 tok/s`, `PPL 5.0599`). Crucially uncovered the **Speculative–Weight Alignment Law** when stacked with `R16 v3`: fine-tuning backbone weights drifts hidden geometry away from the drafter, making zero-FT `R14 k=6 (α=0)` (`294.7 tok/s`) faster by `+86.6 tok/s` than fine-tuned `R18 k=5` (`208.1 tok/s`)!
- **R19 (40-Core 8:1 GQA Decode & Metal 4 Split-4K Prefill):** 8-SG K-split `uint4` GQA decode + Metal 4 `mpp::tensor_ops` sparse prefill + Split-4K SDPA -> **4,644.5 tok/s** 4K prefill standalone (`4,849 tok/s` stacked, `-3.58 GiB` peak RAM at 8K).
- **R20 (M5 Max Roofline & Active-Bytes Audit):** Measured `506.5 GB/s` sustained DRAM, `2.6–3.0 TB/s` SLC, `2,375.5 MB` active bytes/token, and mapped M5 Max's `K*=16` flat Metal 4 tensor-op window — providing the architectural blueprint for stacking `R06` + `R07` + `R15` + `R16` + `R19`.
