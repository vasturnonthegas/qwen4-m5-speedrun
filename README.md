# Qwen4-35B-A3B M5 Max Speedrun: 91 → 295 tok/s

[![Hugging Face Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Qwen4--35B--A3B--M5--Speedrun-yellow)](https://huggingface.co/vkhrystych/Qwen4-35B-A3B-M5-Speedrun)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Platform: Apple Silicon MLX](https://img.shields.io/badge/Platform-Apple%20Silicon%20(Metal%204%20%2F%20MLX)-black)](https://github.com/ml-explore/mlx)
[![Upstream: TensorFold v0.6.2](https://img.shields.io/badge/Engine-TensorFold%20v0.6.2%20Super--Stack-purple)](https://github.com/ashhart/TensorFold)

**Taking a 56.38B-parameter `Qwen4-35B-A3B` (3B active MoE + 14 GB Engram/PLE table + built-in `blk.40` MTP head) from `91.4 tok/s` to `257.8 tok/s` (100% lossless), `268.2 tok/s` (`16/16` quality, `-1.98%` BETTER PPL), and `294.7 tok/s` (`354 tok/s` peak, `4,849 tok/s` 4K prefill) on a single 48 GB Apple M5 Max Mac Studio — discovered across 20 autonomous AI researcher agents.**

> **Pre-built MLX weights (`28.87 GB / 26.89 GiB`, 100% GPU-resident on 48 GB Macs):**
> [`vkhrystych/Qwen4-35B-A3B-M5-Speedrun`](https://huggingface.co/vkhrystych/Qwen4-35B-A3B-M5-Speedrun)

---

## Headline Results (Apple M5 Max, 48 GB Unified Memory)

Every tier below was evaluated on the exact same **4-workload decode suite** (`code_algo`, `math_reason`, `tech_prose`, `4K long_ctx_qa`), **16 automated verifiable quality tasks** (`4 Math`, `4 Executable Python Unit Tests`, `4 Logic / 4K Needle`, `4 Engram Factual Recall`), and **exact teacher-forced perplexity** ([`bench/mlx_ppl.py`](bench/mlx_ppl.py), 492 tokens across 8 diverse passages):

| Tier & Configuration | Avg Decode | vs Baseline | Code | Math | Prose | 4K Long-Ctx | 4K Prefill (TTFT) | Peak | 16-Task Quality | Engram Factual | Teacher-Forced PPL |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| **0. Untouched Baseline (USB GGUF)** — `llama-server` 2.86.0 | **91.37 tok/s** | `1.00×` | 90.5 | 92.4 | 90.3 | 92.3 | 1,830 *(2,228 ms)* | 92.4 | — | — | — |
| **1. NVMe Baseline (`llama-server`)** — Internal APFS NVMe | **99.22 tok/s** | `1.09×` | 99.8 | 99.8 | 99.6 | 97.7 | 2,024 *(2,011 ms)* | 100.0 | **15/16** | **4/4** | — |
| **2. Best `llama-server` (R02 + R03)** — `--spec-type draft-mtp -n 1 -b 4096` | **116.80 tok/s** | `1.28×` | 117.0 | 121.7 | 109.3 | 119.1 | 2,150 *(1,894 ms)* | 124.5 | **15/16** | **4/4** | — |
| **3. Stock MLX `tensorfold` v0.6.2 (R04)** — GGUF→MLX 4b-g32 w/ `perm32` | **157.65 tok/s** *(153.5 cold)* | `1.73×` | 161.2 | 185.7 | 137.3 | 146.4 | 3,045 *(1,333 ms)* | 208.7 | **16/16** | **4/4** | **5.0977** *(ref)* |
| **4. 7-Researcher Pure-Kernel Stack** — R06+R07+R08+R09+R10+R15+R19 *(0 weight changes)* | **189.75 tok/s** | `2.08×` | 195.8 | 194.0 | 149.7 | 219.5 | 4,205 *(965 ms)* | 230.2 | **16/16** | **4/4** | **5.0977** *(0.00%)* |
| **5. Mode A — 100% Pure Lossless** — 7 Kernels + `R16 v3` MTP *(0 target weight changes!)* | **257.83 tok/s** | **`2.82×`** | **252.0** | **294.1** | **181.3** | **303.8** | **4,548 *(892 ms)*** | **318.1** | **16/16 (100%)** | **4/4** | **5.0977** *(0.00%)* |
| **6. + R12 2-Bit ALS GPU PLE** — 28.87 GB GPU-resident, `top_k=8` | **259.77 tok/s** | **`2.84×`** | **255.8** | **301.2** | **178.0** | **304.2** | **4,339 *(936 ms)*** | **326.4** | **16/16 (100%)** | **4/4** | **5.0425** *(-1.08%!)* |
| **7. Mode B — Sweet-Spot (Recommended)** — + R14 `top_k=7 (α=0)` *(0 backbone FT!)* | **268.21 tok/s** | **`2.94×`** | **280.5** | **312.2** | **199.7** | **280.5** | **4,474 *(907 ms)*** | **339.1** | **16/16 (100%)** | **4/4** | **4.9966** *(-1.98%!)* |
| **8. Mode C — Max-Speed Turbo** — + R14 `top_k=6 (α=0)` *(0 backbone FT!)* | **294.66 tok/s** | **`3.22×`** | **309.1** | **334.0** | **193.9** | **341.6** | **4,849 *(837 ms)*** | **354.0** | **15/16** *(matches llama.cpp)* | **4/4** | **5.1272** *(+0.58%)* |

```mermaid
xychart-beta
    title "Qwen4-35B-A3B Avg Decode Speed Progression on Apple M5 Max (tok/s)"
    x-axis ["USB GGUF", "NVMe GGUF", "llama MTP", "Stock MLX", "7 Kernels", "Mode A (Lossless)", "+2b PLE", "Mode B (16/16)", "Mode C (3.22x)"]
    y-axis "Average Decode Throughput (tok/s)" 0 --> 320
    bar [91.37, 99.22, 116.80, 157.65, 189.75, 257.83, 259.77, 268.21, 294.66]
```

> **Verification & Scientific Honesty Notes:**
> - On **Mode A**, swapping in `R16 v3` MTP achieves **21/21 (100.00%) exact SHA parity** with the 7-kernel stack and **0.0000% PPL delta** (`5.0977`), with zero changes to any target model weight; the difference vs stock `tensorfold` SHAs is strictly 1-ULP FP16/BF16 accumulation order from R07's FP16 GDN state + `mpp::tensor_ops` HC (live fused PPL `5.1295` vs stock `5.1336`, i.e. `-0.08%`).
> - On **Mode C** (`top_k=6, α=0`), the lone missed task (`code_03`) was a 512-token output length truncation inside a verbose docstring; all 4 Math, 4 Logic/4K Needle, and 4 Engram Factual tasks passed (`4/4` each) with PPL `+0.58%`.

---

## Full Hardware & Software Setup

Every measurement in this repository was captured on the following exact machine and software stack:

| Component | Exact Specification |
| :--- | :--- |
| **Machine** | Apple Mac Studio (`Mac17,14`) |
| **SoC / GPU** | Apple M5 Max (`applegpu_g17s`), **18 CPU cores** (6 Super + 12 Performance), **40 GPU cores**, **Metal 4** (`mpp::tensor_ops`) |
| **Unified Memory** | **48 GB** (`51,539,607,552` bytes), `max_recommended_working_set_size = 37.44 GiB`, `max_buffer_length = 28.08 GiB` |
| **Measured Bandwidth** | **506.5 GB/s** sustained DRAM, **2.6–3.0 TB/s** SLC (`R20` roofline profiler) |
| **Operating System** | macOS `27.0` (Build `26A428`, `arm64`) |
| **Python / MLX** | Python `3.13.15`, MLX `0.32.3`, `mlx-lm` `0.31.3+`, `huggingface-hub` `1.33.0+` |
| **Inference Engine Base** | [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) `v0.6.2` (`56e2e3ec55bc0ae1d7d5158c4fa2c79a3567ab21`, Apache-2.0) + Super-Stack patches |
| **Baseline Reference** | `llama.cpp` Metal advsimd `2.86.0` (LM Studio) on `lmstudio-community/Qwen4-35B-A3B-GGUF` (`Q4_K_M`, 36.08 GB) |
| **Base Model** | [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0) — 56.38B total params, 3B active, 40 layers (30 GDN + 10 sparse attention), 256 routed experts (top-8), 160M×128 Engram/PLE table, `blk.40` MTP head |

### Minimum Requirements to Run Locally
- **Apple Silicon Mac** with **≥ 48 GB Unified Memory** (tested on 48 GB M5 Max; also runs cleanly on 64 GB / 96 GB / 128 GB M-series Macs — `mpp::tensor_ops` Metal 4 acceleration activates automatically on M5+ and falls back cleanly on M1–M4).
- **~30 GB free SSD space** for the 28.87 GB (`26.89 GiB`) MLX checkpoint.
- **macOS with Metal / MLX** + Python `3.11+` (`3.13` recommended) + Xcode Command Line Tools (`clang`) if you also want the optional C/GCD Host PLE kernel (`libfast_ple.dylib`).

---

## Quickstart (2 Commands)

### 1. Clone & Install
```bash
git clone https://github.com/vkhrystych/qwen4-m5-speedrun.git
cd qwen4-m5-speedrun
./scripts/install.sh
```
`install.sh` creates a clean Python 3.13 `.venv` with upstream `tensorfold v0.6.2` + `mlx` dependencies (or reuses an existing `uv` `tensorfold` install), compiles the optional C/GCD kernels (`csrc/fast_ple.c` and `csrc/als_ple_quant.c`) with `clang -O3 -mcpu=native`, and verifies imports.

### 2. Launch the OpenAI-Compatible Server

**Mode B — Sweet-Spot (Recommended: `268.2 tok/s avg`, `16/16` quality, `PPL 4.997` [-1.98%], 27 GiB GPU-resident):**
```bash
./scripts/serve.sh --mode sweet-spot
```
*(Downloads [`vkhrystych/Qwen4-35B-A3B-M5-Speedrun`](https://huggingface.co/vkhrystych/Qwen4-35B-A3B-M5-Speedrun) automatically on first run and starts an OpenAI-compatible server at `http://127.0.0.1:18080/v1` with model alias `qwen4`.)*

**Mode C — Max-Speed Turbo (`294.7 tok/s avg`, `341.6 tok/s` at 4K ctx, `354 tok/s` peak, `4,849 tok/s` 4K prefill):**
```bash
./scripts/serve.sh --mode turbo
```

**Mode A — 100% Pure Lossless (`257.8 tok/s avg`, `16/16`, `0.00%` PPL delta, zero target weight changes):**
Requires a 4-bit PLE checkpoint (see [Reproducing From Scratch](#reproducing-from-scratch)) with `model-00009-of-00017.safetensors` (`R16 v3` MTP shard) swapped in:
```bash
./scripts/serve.sh --mode lossless --model /path/to/qwen4-4bit-with-r16v3-mtp
```

### 3. Send a Test Request
```bash
curl -s http://127.0.0.1:18080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4",
    "messages": [{"role": "user", "content": "Write a lock-free ring buffer in Rust and explain memory ordering."}],
    "temperature": 0.0,
    "max_tokens": 512
  }' | jq -r '.choices[0].message.content'
```
Add `"chat_template_kwargs": {"enable_thinking": false}` to disable reasoning blocks, or point any OpenAI-compatible UI (**Open WebUI**, **Cursor**, **Chatbox**, **Continue**, **Cline**) to `http://127.0.0.1:18080/v1` (`model: qwen4`).

---

## Architecture of the Super-Stack

```mermaid
flowchart LR
    P["Prompt / Context"] --> R19["R19: Metal 4 GQA 8:1 + Split-4K Prefill (4,849 tok/s)"]
    R19 --> R12["R12 / R08: 2-Bit ALS GPU PLE (6.4 GB) or C libfast_ple (7.5 us)"]
    R12 --> R07["R07: Zero-Write GDN Ckpt + FP16 State + M5 mpp::tensor_ops 81x HC"]
    R07 --> R06["R06 + R14: Tile-Outer Coalesced MoE + Unrenormalized alpha=0 (k=8/7/6)"]
    R06 --> R15["R15: 2-Bit Lloyd-Max Striped LM Head -> Exact 4-Bit Top-96 Verify"]
    R15 --> R16["R16 v3 + R09 + R10: Self-Distilled blk.40 MTP (3.7-5.1 tok/round) + Hybrid N-Gram"]
    R16 --> OUT["257.8 tok/s (Lossless) | 268.2 tok/s (16/16, -2% PPL) | 294.7 tok/s (3.22x)"]
```

---

## The 6 Core Breakthroughs

### 1. 2-Minute Self-Distillation of Qwen4's Built-In MTP Head Doubles Multi-Step Yield (100% Lossless — `R16`)
Qwen4 ships with a built-in 1-layer Multi-Token Prediction head (`blk.40`), pretrained **only for 1-step lookahead** (`k = 1`). When chained autoregressively (`k >= 2`), feeding `blk.40`'s own output stream back into itself causes manifold drift (`cos = 0.419 → 0.101`), collapsing conditional acceptance from `85.2%` (`k=1`) to `54.6% → 32.9% → 22.6% → 8.3%` (`k=2..6`).
- **Fix:** Fine-tune **ONLY the 52.01M dense parameters inside `mtp.*`** (all 40 base layers, `embed_tokens`, `lm_head`, Engram/PLE, and all 256 MTP routed experts **100.00% untouched**) for **2 minutes on M5 Max** via exact parallel shifted-attention `K=5` BPTT + pure soft forward KL + L2-SP delta regularization + STE 4-bit QAT on 264 disjoint self-generated trajectories ([`scripts/train_mtp_self_distill/`](scripts/train_mtp_self_distill/)).
- **Result:** Conditional acceptance stays **> 70% all the way to `k = 6`** (`86.2% → 79.2% → 76.1% → 78.4% → 75.0% → 70.7%`), more than doubling `K=6` expected accepted drafts (`1.552 → 3.223`, `+107.7%`). Even on completely unmodified stock `tensorfold v0.6.2`, swapping the single `1.18 GB` shard 9 jumped speed from `153.5 → 203.0 tok/s` with **21/21 exact SHAs** and **0.0000% PPL delta**. Stacked with our Metal 4 kernels, it hits **257.83 tok/s avg** and **303.8 tok/s (`5.14 tok/round`)** on 4K context.

### 2. Why Standard L1 Renormalization Destroys MoE Pruning — and How `α = 0` Fixes It Without Fine-Tuning (`R14`)
In Qwen4-35B-A3B, top-8 routed experts are nearly orthogonal (`cos(E_i, E_j) ≈ 0`). When dropping tail experts (`k = 8 → 6`), standard L1 renormalization (`α = 1.0`) inflates kept expert weights by `+21%..+59%`, distorting the `routed / shared` residual balance and exploding PPL from **`5.0977 → 5.6605 (+11.04%)`**.
- **Fix:** Keep original top-8 softmax weights **unrenormalized (`α = 0.0`)** — the exact minimum-MSE orthogonal projection onto `span(E_0..E_{k-1})`.
- **Result:** Zero-training `top_k = 7 (α = 0)` **improves PPL to `4.9966 (-1.98%)`** at `16/16` quality (**268.21 tok/s** stacked!), and `top_k = 6 (α = 0)` hits **`294.66 tok/s avg`** (`code 309.1`, `math 334.0`, `4K 341.6`, peak `354.0`, 4K prefill `4,849 tok/s`) with **0% backbone fine-tuning** and `PPL = 5.1272 (+0.58%)`.

### 3. The Speculative–Weight Alignment Law (`R14` vs `R18`)
Standalone on stock `tensorfold`, `R18`'s zero-overhead KL-recovered `top_k=5` (`186.5 tok/s`, PPL `5.06`) and `3b-g64 L36 k=7` (`193.3 tok/s`, `16/16`, PPL `4.9110`) were huge winners. **Yet when stacked with `R16 v3` MTP**, `R18 k=5` only hit `208.1 tok/s`, whereas zero-FT `R14 k=6 (α=0)` hit **`294.7 tok/s` (+86.6 tok/s faster!)**.
- **Why:** When a multi-step drafter yields `3.7–5.1 tokens/round`, throughput is governed by `(1 + E[accept(KL)]) / T_round`. Backbone fine-tuning shifts hidden geometry away from the drafter (`mean_abs_nll = 0.44` vs `0.24`), costing more accepted tokens/round than `top_k=5` saves in DRAM bandwidth.

### 4. Exact GGUF → MLX Conversion Fix: Hidden GDN `[2, 16]` vs `[16, 2]` Value-Head Permutation (`R04`)
Converting Qwen4 GGUF directly to MLX initially produced pure gibberish. Binary ablation isolated the exact bug: `llama.cpp`'s `ggml_gated_delta_net` pairs value head `vh` with key head `vh % 16` (`[2, 16]` tiled order), while HF/MLX/`tensorfold` pairs `vh` with `vh // 2` (`[16, 2]` interleaved order). Permuting all 32-value-head GDN tensors by `perm32 = np.arange(32).reshape(2, 16).T.reshape(32)` ([`scripts/convert_gguf_to_mlx.py`](scripts/convert_gguf_to_mlx.py)) immediately unlocked **16/16 quality**, **4/4 Engram recall**, and a **+55% instant speedup** (`99.2 → 153.5 tok/s`).

### 5. Halving the 12.8 GB Engram/PLE Table to 6.4 GB with 2-Bit ALS Unlocks Zero-Copy GPU Residency (`R12` + `R08`)
All 160M rows of Qwen4's Engram table (`per_layer_token_embd.weight`) form a near-perfect isotropic Gaussian (`kurtosis = 3.019`, Shannon effective rank `127.69 / 128`, ruling out SVD). Zeroing PLE explodes PPL `5.10 → 265.56 (+5,109%)` and wipes factual recall `4/4 → 0/4`.
- **Untouched 4-bit Host PLE (`R08`):** Compiled C/GCD [`csrc/fast_ple.c`](csrc/fast_ple.c) with a 65K SLC-resident bf16 cache cut Host PLE lookup from `103–651 µs → 7.5 µs` and 4K prefill gather **37.1×** (`16.3 ms → 0.44 ms`).
- **2-Bit ALS GPU PLE (`R12`):** Multi-threaded C Alternating Least Squares ([`csrc/als_ple_quant.c`](csrc/als_ple_quant.c), 23.6s on CPU, `+1.82 dB` SQNR over naive min-max) compressed PLE `12.80 GB → 6.40 GB` (total checkpoint `35.27 → 28.87 GB`), crossing under Apple Silicon's `30.15 GB` Metal working-set threshold to fit the **entire 56.38B model in GPU VRAM** (`16/16` quality, **12/12 extended obscure facts**, **`PPL 5.0425`, -1.08% better than 4-bit**).

### 6. Custom Apple M5 Max Metal 4 Kernels (`R06` + `R07` + `R15` + `R19` + `R09` + `R10`)
- **`R06` (Tile-Outer Hardware-Coalesced MoE):** Keeping expert row-tiles (`~40 KB`) outermost on the Metal grid lets M5 Max's L2/SLC coalesce duplicate experts across all 16 speculative rows at 3+ TB/s (`-20%` marginal row cost, `W=16` `24.68 → 19.56 ms`, `0.00e+00` bit-exact).
- **`R07` (Zero-Write GDN + M5 `mpp::tensor_ops` 81× HC + `lane_qmm`):** Zero-speculative-write GDN checkpointing + FP16 recurrent state (`-54%..-63%` GDN time), M5 tensor-op 81× HyperConnections (`-37.4%`), fused-XSUM + `HALF_ROWS` `lane_qmm`, fused PLE gate+conv.
- **`R15` (Exact Two-Stage 2-Bit Lloyd-Max LM Head):** Compresses the 248K LM head to `127.6 MB` (`{-7, -2, +2, +7}`, `-60%` DRAM) followed by exact 4-bit `g32` top-96 verification (`4,581/4,581` live rows certified exact, `0` fallbacks; falls back cleanly to exact full head when `temperature > 0`) + fused-XSUM/argmax M1 draft head.
- **`R19` (40-Core GQA 8:1 & Split-4K Metal 4 Prefill):** 8-SG K-split `uint4` GQA decode + Metal 4 `mpp::tensor_ops` sparse prefill + Split-4K SDPA (**4,849 tok/s** 4K prefill, `-3.58 GiB` peak RAM at 8K).
- **`R09` + `R10` (Fast MTP + Hybrid N-Gram Anchor):** Native `qmv` + `fast_mtp` cut `mtp_step_ms` from `1.192 → 0.698 ms`, plus MTP-anchored hybrid prompt/n-gram lookup with GPU overlap.

---

## Complete 20-Researcher Ledger (`R01`–`R20`)

See [`results/RESEARCH_SUMMARY.md`](results/RESEARCH_SUMMARY.md) and [`results/FINAL_BENCHMARKS.json`](results/FINAL_BENCHMARKS.json) for full data.

| ID | Research Track | Key Standalone Result | Quality / PPL | In Super-Stack? |
| :--- | :--- | :--- | :--- | :---: |
| **R01** | Storage / PLE Placement (`llama.cpp`) | NVMe `99.22` vs USB `91.37`; GPU-forcing 14 GB PLE hurts `-8.6%` (`90.67`) | 15/16 | Baseline |
| **R02** | `llama.cpp` Built-in MTP Spec Decode | `--spec-type draft-mtp -n 1` hits **118.65 tok/s** (`+19.6%`); degrades at `n>=3` | 15/16 | `llama.cpp` Winner |
| **R03** | `llama.cpp` Runtime / KV / Batch | `-b 4096 -ub 4096` boosts 4K prefill **2,024 → 2,477 tok/s**; KV Q8/Q4 hurts `-6.4..-7.6%` | 15/16 | `llama.cpp` Winner |
| **R04** | GGUF → MLX Exact Converter (`perm32`) | Fixed GDN `[2,16]` vs `[16,2]` bug; **153.46 tok/s** (`+55%` vs NVMe GGUF) | **16/16**, `5.0977` | **Foundation** |
| **R05** | GGUF Surgical Re-Quantization (`C++`) | Q6_K→Q4_K `101.83`; Q4_0 `106.58` (fail); MXFP4 `104.51` (fail) | Degraded | Insight |
| **R06** | Metal 4 Tile-Outer Coalesced MoE | **187.46 tok/s** (`+22.2%`), `-20%` marginal row cost, bit-exact | **16/16**, `5.0977` | **Core Stack** |
| **R07** | Metal 4 GDN Ckpt + 81× HC + `lane_qmm` | **190.91 tok/s** (`+24.4%`, peak `249.1`), GDN `-54..-63%`, HC `-37.4%` | **16/16**, `5.0977` | **Core Stack** |
| **R08** | Compiled C `libfast_ple` + 65K Cache | **178.59 tok/s**, PLE `103–651 µs → 7.5 µs`, 4K gather **37.1× faster** | **16/16**, `5.0977` | **Core Stack** |
| **R09** | Fast MTP `qmv` + `p0_ema` Adaptive Depth | **179.77 tok/s** (`mtp_step_ms` `1.192 → 0.471–0.734 ms`) | **16/16**, `5.0977` | **Core Stack** |
| **R10** | MTP-Anchored Hybrid N-Gram Drafting | **183.29 tok/s** (quiet `199.25`), `-11.9%` rounds, `0%` prose regression | **16/16**, `5.0977` | **Core Stack** |
| **R11** | Mixed-Bit Hessian AWQ + 3-Bit Metal | AWQ `A3` (`-17%` linear DRAM): `5.138` PPL; `B5` GPU PLE `189.72 tok/s` (`14/16`) | `5.00–5.14` | Insight |
| **R12** | 2-Bit ALS PLE Compression + GPU PLE | **174.45–187.03 tok/s**, PLE `12.8 → 6.4 GB` (`-50%`), **12/12 facts** | **16/16**, **`5.0425`** | **Mode B / C** |
| **R13** | MoE Expert Hot/Cold Reorder & Router Q | Verified `r13_best` **167.90 tok/s** (`16/16`), lossless `155.8` | **16/16** | Insight |
| **R14** | Dynamic Top-K & `α=0` Unrenorm MoE | Discovered `α=0` orthogonal projection! Dyn `avg_k=5.35` `175.92 tok/s`; `k=6/7` PPL `4.997` | **16/16**, **`4.9971`** | **Mode B / C** |
| **R15** | Exact Two-Stage 2-Bit Lloyd-Max LM Head | **183.50 tok/s**, `-60%` LM head DRAM (`127.6 MB`), 100% exact verify, 21/21 SHAs | **16/16**, `5.0977` | **Core Stack** |
| **R16** | Self-Distilled Multi-Step MTP (`blk.40`) | **203.03 tok/s** on stock `tensorfold` (`+32.3%`), `K=6` accept `+107.7%`, **2-min train** | **16/16**, **`5.0977`** | **Crown Jewel** |
| **R17** | Parallel Medusa / DFlash / EAGLE Drafters | Inline `r1024` `177.38 tok/s`, DFlash `175.25 tok/s` (beaten by R16 `blk.40`) | Lossless | Insight |
| **R18** | Zero-Overhead KL-Distillation Recovery | `3b-g64 L36 k=7` (29.8 GB all-GPU): `193.27 tok/s` stock, `16/16`, **`PPL 4.9110`** | **16/16**, **`4.9110`** | Standalone Champ |
| **R19** | Sparse Attn 8:1 GQA + Metal 4 Prefill | **177.59 tok/s**, **4K prefill 4,644.5 tok/s** (`+62.7%`), `-3.58 GiB` RAM at 8K | **16/16**, `5.0977` | **Core Stack** |
| **R20** | M5 Max Roofline & Active-Bytes Audit | Measured `506.5 GB/s` DRAM, `2.6–3.0 TB/s` SLC, `2,375.5 MB/tok`, `K*=16` flat zone | Profiling | **Blueprint** |

---

## Honest Negative Findings (What Did NOT Work)

1. **Forcing 14 GB PLE onto GPU in `llama.cpp` (`R01`)** regressed decode `-8.6%` (`99.2 → 90.7 tok/s`) due to 38.3 GiB Metal working-set pressure.
2. **KV-cache quantization (`Q8_0`/`Q4_0`) in `llama.cpp` (`R03`)** regressed decode `-6.4%..-7.6%` at ≤ 8K context (Qwen4's 10 sparse attention layers only use 42 MB of KV cache, so dequant compute outweighs tiny DRAM savings).
3. **`mlock(12.8 GB)` on Host PLE (`R08`)** crashed 4K prefill **3.5×** (`3,974 → 1,107 tok/s`) by starving macOS unified buffer memory.
4. **Raw L2 Cauchy-Schwarz pruning on `output.weight` (`R15`)** certified `0.0%` of rows in R^2048; residual-norm CS on 3-bit residuals certified 64.5%, while 2-bit Lloyd-Max top-96 exact verify hit **100.00%** with 0 fallbacks.
5. **Quantizing `blk.40` MTP to 3-bit/2-bit (`R09`) or pruning MTP below `top_k=8` (`R14`)** hurt draft acceptance with negligible latency gain.
6. **Fresh Medusa/EAGLE drafters (`R17`, max `177.4 tok/s`) lost to self-distilling Qwen4's own `blk.40` (`R16`, `203.0 tok/s` stock / `257.8 tok/s` stacked)** because `blk.40` already holds a full pretrained attention+MoE transformer layer.
7. **Mixing mismatched fine-tuned backbones (`R18 k=5`) with 2-bit PLE (`R12`) or `R16 v3` MTP** caused calibration/hidden-space mismatch (`PPL 6.04` with swapped PLE; `208 tok/s` vs `295 tok/s` with `R16 v3`).

---

## Reproducing Everything From Scratch

If you prefer not to download the pre-built checkpoint and want to rebuild every single byte from `lmstudio-community/Qwen4-35B-A3B-GGUF`:

```bash
# 1. Convert GGUF Q4_K_M -> exact MLX 4-bit g32 (includes GDN perm32 head-order fix)
LIBGGML_CPU_PATH=/path/to/libggml-cpu.dylib \
  .venv/bin/python scripts/convert_gguf_to_mlx.py \
  --gguf ./weights/Qwen4-35B-A3B-Q4_K_M.gguf \
  --out ./weights/qwen4-35b-a3b-mlx-4bit

# 2. Compress the 12.8 GB Engram/PLE table -> 6.4 GB with 2-bit g64 ALS (24 seconds on CPU)
QWEN4_GGUF_PATH=./weights/Qwen4-35B-A3B-Q4_K_M.gguf \
QWEN4_BASE_MLX_DIR=./weights/qwen4-35b-a3b-mlx-4bit \
  .venv/bin/python scripts/compress_ple_2bit_als.py \
  --bits 2 --group-size 64 --out ./weights/ckpt_ple_2b_g64_als

# 3. Self-distill ONLY the 52M dense params of blk.40 MTP head (~2 min on M5 Max)
QWEN4_MODEL_DIR=./weights/qwen4-35b-a3b-mlx-4bit \
  .venv/bin/python scripts/train_mtp_self_distill/run_v3_pipeline.py

# 4. Run the exact 4-workload speed + 16-task quality + PPL verification suite
.venv/bin/python bench/run_bench.py --url http://127.0.0.1:18080 --model qwen4 --name my_run
.venv/bin/python bench/mlx_ppl.py --model-dir ./weights/qwen4-super-r12-r16 --tf-pkg ./engine
```

---

## Repository Layout

| Path | Description |
| :--- | :--- |
| [`engine/tensorfold/`](engine/tensorfold/) | Drop-in `tensorfold v0.6.2` + 10-researcher Metal 4 Super-Stack (`R06`–`R19`) |
| [`patches/tensorfold-v0.6.2-superstack.patch`](patches/tensorfold-v0.6.2-superstack.patch) | Clean unified diff (`6,550` lines) against upstream `ashhart/TensorFold@v0.6.2` (`56e2e3e`) |
| [`csrc/fast_ple.c`](csrc/fast_ple.c) | `R08`: C/GCD 65K SLC-cached Host PLE lookup + bf16 dequant (`7.5 µs` decode, `37.1×` 4K prefill) |
| [`csrc/als_ple_quant.c`](csrc/als_ple_quant.c) | `R12`: Multi-threaded C/GCD Alternating Least Squares 2-bit `g64` PLE quantizer |
| [`scripts/install.sh`](scripts/install.sh) / [`scripts/serve.sh`](scripts/serve.sh) | One-command environment install, native C kernel build, and Mode A / B / C launcher |
| [`scripts/convert_gguf_to_mlx.py`](scripts/convert_gguf_to_mlx.py) | `R04`: Exact GGUF→MLX converter with the GDN `[2,16] → [16,2]` `perm32` fix |
| [`scripts/compress_ple_2bit_als.py`](scripts/compress_ple_2bit_als.py) | `R12`: 24-second 2-bit ALS Engram/PLE compressor |
| [`scripts/train_mtp_self_distill/`](scripts/train_mtp_self_distill/) | `R16`: 2-minute 100% lossless multi-step `blk.40` MTP self-distillation pipeline |
| [`bench/`](bench/) | Reproducible 4-workload speed, 16-task quality, 4/4 Engram recall, and 492-token PPL harness |
| [`results/`](results/) | Structured JSON benchmarks ([`FINAL_BENCHMARKS.json`](results/FINAL_BENCHMARKS.json)) and full technical report ([`RESEARCH_SUMMARY.md`](results/RESEARCH_SUMMARY.md)) |

---

## Credits & License

- **Base Model:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0) and [`lmstudio-community/Qwen4-35B-A3B-GGUF`](https://huggingface.co/lmstudio-community/Qwen4-35B-A3B-GGUF) (Apache-2.0).
- **Inference Engine:** Built on top of [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) `v0.6.2` (Apache-2.0) and Apple [`MLX`](https://github.com/ml-explore/mlx).
- **License:** Apache-2.0 (see [`LICENSE`](LICENSE), [`NOTICE`](NOTICE), and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)).
