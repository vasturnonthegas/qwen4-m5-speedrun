# Q5 Results: Qwen4 Reusable 2-Bit ALS PLE Splicer & Export CLI

## Overview

Because Qwen4 post-training (`qwen4_frontier_v1_config.json`) freezes all `ple` / `engram` / `ngram` (and `mtp`) weights, every future merged BF16 or quantized MLX fine-tuned Qwen4-35B-A3B checkpoint shares the exact same `160,003,584 × 128` Per-Layer Embedding (PLE) table.

[`scripts/splice_als_ple.py`](scripts/splice_als_ple.py) implements a **100% CPU, zero-GPU-lock** `extract` / `splice` / `verify` pipeline that:
1. Extracts and caches the `6.40 GB` 2-bit (`group_size=64`) ALS PLE table once to `~/.cache/qwen4/ple_2bit_als.safetensors` (via lossless raw tensor streaming from an existing 2-bit ALS checkpoint, or multi-threaded CPU ALS quantization via [`csrc/libals_ple_quant.dylib`](csrc/als_ple_quant.c) from BF16/4-bit/3-bit PLE checkpoints), plus optional companion R16 v3 MTP cache (`~/.cache/qwen4/mtp_r16_v3.safetensors`).
2. Splices the cached 2-bit ALS PLE table into any:
   - **TensorFold MLX checkpoint** (`tensorfold_mlx`, copying or symlinking unchanged backbone shards `1..9` and writing fresh 2-bit ALS PLE shards `10..17`),
   - **`mlx_lm` 4-bit checkpoint** (`mlx_lm_4bit`, e.g., `mlx-community/Qwen4-35B-A3B-4bit-text` or `mlx_lm.convert -q` output, supporting both `--target-format tensorfold` with lossless `g64 -> g32` widening + `around_one -> around_zero` norm conversion + `input_mix_weight_down`/`block_inject_weight` splitting + `shared_expert_gate` dequantization, and `--target-format mlx_lm` with per-head 2-bit row slicing), or
   - **Merged HF BF16 checkpoint** (`hf_bf16`, e.g., `merge_qwen4_lora_shards_streaming` output, stripping `model.visual.*`, splitting `mlp.experts.gate_up_proj`, transposing PyTorch `[C, 1, K]` `conv1d.weight`, skipping the 41 GB BF16 PLE shards, CPU-quantizing backbone weights to `4-bit g32`, and splicing the cached 6.40 GB 2-bit ALS PLE + optional MTP).
3. Updates `config.json` (per-shard or per-head `{"bits": 2, "group_size": 64, "mode": "affine"}` overrides and `ple_eos`-first `eos_token_id`) and `model.safetensors.index.json` (`weight_map` + exact `metadata.total_size`), landing checkpoints at **`28.87 GB` (`26.89 GiB`)** — under Apple Silicon's `30.15 GB` (`0.75 × 37.44 GiB`) host-offload threshold for **100% GPU residency on 48 GiB M5 Max**.

---

## Verification & Benchmark Results (Apple M5 Max, 48 GiB)

### 1. Unit Tests & Native C Kernel Verification (CPU Only)

- Test suite: [`tests/test_splice_als_ple.py`](tests/test_splice_als_ple.py) (`mx.set_default_device(mx.cpu)`, zero GPU usage)
- Result: **7/7 tests passing in 2.184s** (`test_c_als_quantizer_sqnr_and_packing`, `test_extract_from_2bit_checkpoint_and_idempotent_cache`, `test_extract_from_bf16_checkpoint_via_als`, `test_splice_into_tensorfold_4bit_checkpoint`, `test_splice_into_mlx_lm_4bit_to_tensorfold_and_mlx_lm`, `test_splice_into_merged_hf_bf16_checkpoint`, `test_corrupt_or_mismatched_inputs_rejected`).
- Verified `libals_ple_quant.dylib` 2-bit `g64` ALS achieves `> 1.2 dB` SQNR improvement over min-max and matches MLX `mx.dequantize(..., bits=2, group_size=64, dtype=mx.bfloat16)` bit-for-bit (`0.0` diff under two-step `bf16(bf16(sc * q) + bi)` rounding).

### 2. PLE & MTP Cache Extraction (`vkhrystych/Qwen4-35B-A3B-M5-Speedrun`)

| Artifact | Path | Exact Bytes | Size (GB / GiB) | Details | Wall Time |
| :--- | :--- | ---: | ---: | :--- | ---: |
| **2-Bit ALS PLE Cache** | `~/.cache/qwen4/ple_2bit_als.safetensors` | `6,400,180,080` | `6.4002 GB` (`5.9606 GiB`) | 128 shards × 1,250,028 rows (`160,003,584 × 128`), `bits=2, group_size=64`, + 3 `I64` constants; SHA-256 `58f69ebd71dfec1e2f2a227e971a1b0860861be4980eaba8ac74498fb1eebced` | `1.98s` (`0.007s` cache hit) |
| **Companion MTP Cache** | `~/.cache/qwen4/mtp_r16_v3.safetensors` | `537,494,376` | `537.49 MB` | 74 `language_model.mtp.*` tensors (`R16 v3` self-distilled `blk.40`) | included above |

### 3. Spliced Checkpoint Size, Residency & Parity

| Check | Reference (`Qwen4-35B-A3B-M5-Speedrun`) | Spliced Roundtrip (`/tmp/q5_spliced_speedrun`) | Cross-Format Splice (`mlx-community/Qwen4-35B-A3B-4bit-text` → TensorFold) |
| :--- | ---: | ---: | ---: |
| **Source Size → Spliced Size** | `28,869,244,717` B (`28.869 GB`) | `28,869,244,999` B (`28.869 GB` / `26.887 GiB`) | `31.26 GB` → `28,869,244,336` B (`28.869 GB` / `26.887 GiB`) |
| **CPU Splice Wall Time** | — | `1.62s` (`--link-unchanged`, 384/384 PLE tensors bit-exact) | `15.29s` (`g64 → g32` widened + norm recentered + PLE + MTP spliced) |
| **Auto `ngrams_on_host` (`TF_NGRAM_HOST` unset)** | `False` (100% GPU-resident) | **`False`** (100% GPU-resident) | **`False`** (100% GPU-resident) |
| **Fused Decode Width / MTP** | `exact_width=16`, `has_mtp=True` | `exact_width=16`, `has_mtp=True` | `exact_width=16`, `has_mtp=True` |
| **Load Time (Metal 4)** | `11.13s` | `10.19s` | `9.47s` |
| **Active / Peak GPU Memory** | `28.776 GiB` / `31.554 GiB` (`0.993 GiB` RSS) | `28.776 GiB` / `31.554 GiB` (`1.113 GiB` RSS) | `28.776 GiB` / `31.554 GiB` (`2.177 GiB` RSS) |
| **Max Abs Logit Diff vs Ref (4 prompts)** | — | **`0.000000`** (`0.0` across all 4 prompts) | — |
| **Teacher-Forced PPL (492 tokens, 8 passages)** | `5.083424` | **`5.083424`** (`0.0` delta) | `6.068921` *(unmodified `mlx-community` baseline: `5.834571`)* |
| **Greedy Generation Token-ID SHA-256 Parity** | ref | **`6/6` (100% exact)** (`466` tokens) | `6/6` tasks pass (`678` tokens) |
| **Engram Factual Recall (`fact_01..04`)** | `4/4` | **`4/4`** | **`4/4`** |

> **Note on cross-format PPL (`5.8346` → `6.0689`):** Unmodified `mlx-community/Qwen4-35B-A3B-4bit-text` (`4-bit g64` directly from BF16, peak Metal `29.627 GiB`) already scores `5.8346` PPL vs `Speedrun`'s `5.0834` (which converted from `GGUF Q4_K_M` with `Q6_K`/`Q5_0` sensitive layers into `4-bit g32`). Splicing `Speedrun`'s GGUF-`Q5_0`-derived 2-bit ALS PLE onto the HF-derived `mlx-community` backbone adds `+4.0%` PPL (`+0.234`, consistent with `README.md`'s cross-source PLE note) while preserving `4/4` Engram recall and dropping size from `31.26 GB` → `28.87 GB`. For HF-BF16-derived post-training runs, run `splice_als_ple.py extract --source <base_HF_BF16>` once so the cached 2-bit ALS PLE matches the HF BF16 backbone precision directly.

### 4. End-to-End Server Throughput & Quality (`./scripts/serve.sh --mode sweet-spot`)

Measured on spliced `/tmp/q5_spliced_speedrun` (`Mode B: top_k=7, α=0`, GPU 2-bit ALS PLE + R16 v3 MTP, server healthy in `16.70s`, `22.0 GiB` wired, process RSS `0.665 GiB` / `697,024 KB`) via `bench/run_bench.py`:

| Metric / Workload | Measured Result | Notes |
| :--- | ---: | :--- |
| **Average Decode Speed (4 Workloads)** | **`257.99 tok/s`** | `short_avg = 252.49 tok/s`, `avg_e2e = 203.28 tok/s` |
| `code_algo` (`256` tokens) | **`284.77 tok/s`** | TTFT `72.72 ms`, prompt `1,003.85 tok/s` |
| `math_reason` (`256` tokens) | **`287.11 tok/s`** | TTFT `70.23 ms`, prompt `982.50 tok/s` |
| `tech_prose` (`256` tokens) | **`185.60 tok/s`** | TTFT `70.56 ms`, prompt `992.13 tok/s` |
| `long_ctx_qa` (`4,059` prompt tokens, `160` tokens) | **`274.46 tok/s`** | TTFT **`950.20 ms`**, 4K prefill **`4,271.72 tok/s`** |
| **Peak Decode (16-Task Suite)** | **`304.7 tok/s`** | `math_03` (`308.1 tok/s` server log) |
| **16-Task Verifiable Quality Suite** | **`16/16` (100%)** | Math `4/4`, Code `4/4`, Logic/4K Needle `4/4`, Engram Factual `4/4` |
| **R15 LM-Head Exact Certification** | **`4,604 / 4,604` (100.00%)** | `0` overflows, `0` fallback changes |

---

## Usage Recipes

```bash
# 1. Extract & cache 6.40 GB 2-bit ALS PLE once (from Speedrun or merged HF BF16 base)
.venv/bin/python scripts/splice_als_ple.py extract \
  --source /path/to/Qwen4-35B-A3B-M5-Speedrun-or-HF-BF16 \
  --cache ~/.cache/qwen4/ple_2bit_als.safetensors \
  --mtp-cache ~/.cache/qwen4/mtp_r16_v3.safetensors

# 2a. Splice into a merged post-trained HF BF16 checkpoint -> 28.87 GB TensorFold GPU-resident
.venv/bin/python scripts/splice_als_ple.py splice \
  --input /path/to/merged_bf16_hf \
  --out ./weights/qwen4-posttrained-2b-ple \
  --cache ~/.cache/qwen4/ple_2bit_als.safetensors

# 2b. Splice into an mlx_lm 4-bit checkpoint -> 28.87 GB TensorFold Super-Stack (g64->g32)
.venv/bin/python scripts/splice_als_ple.py splice \
  --input /path/to/qwen4-mlx-4bit \
  --out ./weights/qwen4-mlx-2b-ple \
  --cache ~/.cache/qwen4/ple_2bit_als.safetensors

# 3. Verify cache or spliced checkpoint integrity & M5 Max GPU-residency
.venv/bin/python scripts/splice_als_ple.py verify \
  --cache ~/.cache/qwen4/ple_2bit_als.safetensors \
  --checkpoint ./weights/qwen4-posttrained-2b-ple
```
