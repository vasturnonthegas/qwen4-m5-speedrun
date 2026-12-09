# Track Q4 Results: Qwen4 Agent Server, 2048-Grid Prefix Cache & `tb256` Parity

## Hardware & Checkpoint Under Test
- **Machine:** Apple M5 Max MacBook Pro (48 GiB unified memory, 40-core GPU `applegpu_g17s`, `max_recommended_working_set_size` ~37.4 GiB)
- **Checkpoint:** `/Users/taj/.cache/huggingface/hub/models--vkhrystych--Qwen4-35B-A3B-M5-Speedrun/snapshots/ba5acde144264957250c071c111432b37c4c3bde` (`qwen4_exp`, 2-bit ALS GPU PLE + R16 v3 MTP)
- **Launch command:**
  ```bash
  ./scripts/serve.sh --mode sweet-spot --port 18080 --context 16384 --prefill-step 2048 --spill-gib 4.0 \
    --alias qwen4 --alias claude-sonnet-4-6 --alias claude-opus-4-6 --alias claude-haiku-4-5-20251001
  ```

---

## 1. Summary of Engineering Changes

1. **2048-Token Grid Block-Aligned GDN + SparseAttention + PLE + MTP Snapshots:**
   - Defaulted `qwen4_exp.engine_settings()` to `steps = (2048, 1024)` (matching `indexer_budget = 2048` and `AttentionCache.step = 256`) and added `--prefill-step` in `cli_args.py` / `cli.py` / `scripts/serve.sh`.
   - Fixed `PrefillPlan.points()` (`engine/tensorfold/engine/prefill_plan.py`) to register the first few message openers (`at[1:4]`) so Qwen4 + tools + system templates (which emit two leading `<|im_start|>system` blocks) still place a chunk boundary directly at the first `<|im_start|>user` turn (`floor(655) -> 652` instead of `0`).
   - Updated `choose_checkpoints()` (`server/checkpoints.py`) and `PromptFill._start_fill()` (`server/prompt_fill.py`) so every 2048-token chunk start and message resume boundary (`>= 256` tokens apart) is snapshotted across `/v1/chat/completions`, `/v1/messages`, and raw token-ID `/v1/completions` (`tb256` Phase 1 -> Phase 2).
   - Expanded `ChatApp` (`server/app.py`) default `checkpoint_slots = max(12 * lanes, 32)`, `pinned_slots = max(8, max_snapshots)`, `--max-snapshots 8`, `--spill-gib 4.0` default in `scripts/serve.sh`, multi-block 2048-grid `shared_prefix_lens` pinning, and explicit `cache_prefix_len` pinning/disk persistence.
   - Hardened `LinearCache` (`drop_spare()`, `state` includes GPU `history`), `AttentionCache` (`transient = ("_pooled_buf",)`, `drop_spare()` trims excess trailing buffer capacity), `MTPCache` (`transient = ("_pooled_buf", "side")`, `materialize()` + `drop_spare()` trim uncommitted drafted/chained entries), and `LaneEngine.copy_single_cache()` (skips `transient` fields cleanly).

2. **Raw Token-ID Completions, `stop_token_ids`, & Exact FP32 Target `logprobs` (`tb256` Parity):**
   - Added `prompt_token_ids`, `stop_token_ids` (remaining active even when `ignore_eos=True`), `include_stop_str_in_output`, `return_token_ids`, and `stop_reason` (`int` token ID or `str` stop string) across `stopping.py`, `request_options.py`, `scheduler.py`, `prompt_fill.py`, `app.py`, and `http.py`.
   - Implemented `capture_mlx()` (`engine/probabilities.py`) and wired it into `FamilyPrefill._family_first`, `FamilyRounds._family_round`, and `SharedRounds._family_round_streams`: bypasses greedy-only head shortcuts only when `stream.probabilities is not None`, computes exact FP32 `logsumexp` over full target logits on accepted rows (`path[:len(got)]`), and formats OpenAI `/v1/completions` `logprobs` (`tokens`, `token_logprobs`, `top_logprobs`, `text_offset`) matching `token_ids` 1-to-1 for `frontier_harness` `TwoPhaseDecodeController`.
   - Fixed `TokenBytes` (`server/probabilities.py`) to unwrap `mlx_lm.TokenizerWrapper` -> `Qwen3_5Tokenizer` -> `tokenizers.Tokenizer` (`backend_tokenizer`).

3. **Fast Streaming SSE, Anthropic `/v1/messages`, & `model-router` (`lmr`/`lo`) Compatibility:**
   - Enabled `TCP_NODELAY` (`disable_nagle_algorithm = True`), `Server.daemon_threads = True`, `allow_reuse_address = True`, `X-Accel-Buffering: no`, `stream_options.include_usage`, `job.chunks` non-blocking burst coalescing, and `IncrementalText` empty-prefix skip (`text.py`).
   - Added `engine/tensorfold/server/anthropic.py` implementing `POST /v1/messages` (streaming SSE `message_start` -> `thinking_delta`/`signature_delta`/`text_delta`/`input_json_delta` -> `message_delta` -> `message_stop` and non-streaming JSON) and `POST /v1/messages/count_tokens`, with Anthropic error envelopes, `cache_control` tolerance, tool use / `tool_result`, `thinking` / `output_config`, and additive usage (`input_tokens = prompt_tokens - cached_tokens`, `cache_read_input_tokens = cached_tokens`).
   - Added read-only/chat Ollama-compatible routes (`GET /api/tags`, `GET /api/ps`, `POST /api/show`, `POST /api/chat`) in `http.py` so `lmr` and `lo` probe residency and dispatch natively.
   - Updated `scripts/serve.sh` for git worktree `.venv` auto-discovery, auto-building `libfast_ple.dylib`, bash 3.2 `set -u` safe empty `EXTRA_ARGS`, and multi-alias flags.

---

## 2. Live M5 Max Verification & Benchmark Results

All live GPU measurements were captured on port `54815` against Qwen4-35B-A3B M5 Speedrun via `bench/verify_q4_agent_server.py` (results saved in [q4_verify_results.json](file:///Users/taj/.t3/worktrees/qwen4-m5-speedrun/q4-agent-server-prefix--c14a40f51762e174/bench/q4_verify_results.json)).

### A. Prefix Cache TTFT Speedup & Persistent Disk Snapshot Reload (`--context 16384`, Mode B)

| Scenario | Prompt Tokens | Cached Tokens | Client SSE TTFT (s) | Engine Prefill (s) | TTFT Speedup | `token_sha` | Disk Snapshot Size |
|---|---:|---:|---:|---:|---:|---|---|
| 4.6K Coding Agent Prompt — **Cold** | 4,675 | 0 | 1.986 s | 1.973 s (~2,369 tok/s) | 1.0x | `7dc340056cdd` | — |
| 4.6K Coding Agent Prompt — **Warm In-Memory** | 4,675 | 4,461 | **0.157 s** | 0.147 s | **12.6x** | `7dc340056cdd` (exact) | — |
| 4.6K Coding Agent Prompt — **Cold Restart Disk Reload** | 4,675 | 2,413 | **0.755 s** | 0.745 s | **2.6x** | `7dc340056cdd` (exact) | 77.3 – 180.9 MiB/ckpt |
| Subagent RepoMap User Prefix (P1 -> P2, short system) | 4,808 -> 4,806 | 0 -> **4,096** | 2.074 s -> **0.429 s** | — | **4.8x** | verified | — |

### B. `tb256` Two-Phase Thinking-Cap Rollback & `stop_token_ids` Parity (`frontier_harness` contract)

Prompt length: `2,658` raw tokens (crossing the `2048`-token grid with open `<think>` header), Phase 1 `max_tokens=258` -> sentence-boundary rollback at `242` tokens -> inject `248069` (`</think>`, `loss_mask=0, phase_tag=0, old_logprob=0.0`) -> Phase 2 continuation (`2,901` tokens):

| Verification Check | Cold / Baseline | Under Test | Measured Metric / Parity |
|---|---|---|---|
| **Phase 2 Prefix Cache Speedup** | Cold P2 (`cached=0`): **0.788 s** TTFT | Cached P2 (`cached=2,654`): **0.147 s** TTFT | **5.4x Phase 2 TTFT speedup** |
| **Cached Phase 2 vs Cold Phase 2 Parity** | `sha = 14f130d8a906` | `sha = 14f130d8a906` | Bit-exact (`max \|Δ logp\| = 0.000000`) |
| **Greedy (`temp=0.0`) MTP vs Serial (`draft: false`)** | Serial `sha = 324cfdca1edb` | MTP `sha = 324cfdca1edb` | Bit-exact (`max \|Δ logp\| = 0.000000`) |
| **Stochastic (`temp=0.2, seed=42`) MTP vs Serial** | Serial `sha = c5693fcd5c9d` | MTP `sha = c5693fcd5c9d` | Bit-exact (`max \|Δ logp\| = 0.000000`) |
| **Custom `stop_token_ids` under `ignore_eos=True`** | Stop ID `[8978]` | Halted on `8978`, `finish_reason="stop"`, `stop_reason=8978` | `len(token_ids) == len(token_logprobs)` |

### C. Streaming SSE Throughput, Anthropic Shim, `lmr`/`lo`, & Peak Memory

| Metric | Mode B (`sweet-spot`, `top_k=7`) | Mode C (`turbo`, `top_k=6`) |
|---|---:|---:|
| **256-Token SSE Decode Speed** | **168.0 tok/s** | **236.0 tok/s** |
| **Warm Short-Prompt SSE TTFT** | **0.070 s** | **0.060 s** |
| **MTP Acceptance Rate / Tokens per Round** | 53.7% / 3.46 tok/round | 46.8% / 3.28 tok/round |
| **SSE Inter-Chunk Latency (75 chunks)** | p50: **20.21 ms**, p95: **24.90 ms** | — |
| **Peak Metal / macOS Physical Footprint RAM** | **30.15 GiB** Metal / **30.49 GiB** RSS (`37.4 GiB` cap) | **28.84 GiB** Metal / **29.35 GiB** RSS |

*Note:* The 256-token prompt was a dense Python B+ tree implementation; `Mode B` and `Mode C` reach higher `tok/s` on higher-acceptance continuations as reported in `README.md`, and all live runs stayed well below the 37.4 GiB unified memory cap.

- **Anthropic `/v1/messages` & `/v1/messages/count_tokens`:** `count_tokens = 669`, streaming Turn 1 (`thinking: enabled`, `read_file` tool) completed in `TTFT = 0.391 s` with `stop_reason = "tool_use"`; Turn 2 sharing the system+tools prefix reported `cache_read_input_tokens = 652` and `input_tokens = 13`.
- **Ollama / `model-router` endpoints:** `/api/ps` and `/api/tags` advertised all served model IDs & aliases (`ba5acde144264957250c071c111432b37c4c3bde`, `qwen4`, `claude-sonnet-4-6`), and `/api/chat` completed cleanly (`done=true`).
- **CPU Unit & Integration Tests:** `unittest discover -s tests -v` (`tests/test_q4_agent_server.py`) — **7/7 passing** on CPU.

---

## 3. Exact Client Configurations

Start the local server once:

```bash
./scripts/serve.sh --mode sweet-spot --port 18080 --context 16384 \
  --alias qwen4 \
  --alias claude-sonnet-4-6 --alias claude-opus-4-6 --alias claude-haiku-4-5-20251001
```

### A. Pi (`~/.pi/agent/models.json`)

Either provider wire format works (`openai-completions` recommended for native OpenAI tool streaming and `reasoning_content`; `anthropic-messages` also supported via the `/v1/messages` shim):

```json
{
  "providers": {
    "qwen4-local": {
      "name": "Qwen4-35B-A3B Super-Stack (OpenAI)",
      "baseUrl": "http://127.0.0.1:18080/v1",
      "api": "openai-completions",
      "apiKey": "tensorfold",
      "compat": {
        "supportsDeveloperRole": false,
        "supportsReasoningEffort": true,
        "thinkingFormat": "qwen-chat-template"
      },
      "models": [
        {
          "id": "qwen4",
          "name": "Qwen4 35B-A3B M5 Speedrun (local)",
          "reasoning": true,
          "input": ["text"],
          "contextWindow": 16384,
          "maxTokens": 8192,
          "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 }
        }
      ]
    },
    "qwen4-anthropic": {
      "name": "Qwen4-35B-A3B Super-Stack (Anthropic)",
      "baseUrl": "http://127.0.0.1:18080",
      "api": "anthropic-messages",
      "apiKey": "tensorfold",
      "models": [
        {
          "id": "claude-sonnet-4-6",
          "name": "Qwen4 35B-A3B via /v1/messages",
          "reasoning": true,
          "input": ["text"],
          "contextWindow": 16384,
          "maxTokens": 8192,
          "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 }
        }
      ]
    }
  }
}
```

Example headless Pi invocation:

```bash
pi -p --provider qwen4-local --model qwen4 --offline --tools read,grep,find,ls \
  "Summarize the caching invariants in engine/tensorfold/server/checkpoints.py" < /dev/null
```

### B. Claude Code (`~/.claude/settings.json` or Environment Variables)

Point Claude Code directly at the `/v1/messages` + `/v1/messages/count_tokens` shim:

```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:18080"
export ANTHROPIC_AUTH_TOKEN="tensorfold"
export ANTHROPIC_API_KEY="tensorfold"
export ANTHROPIC_MODEL="claude-sonnet-4-6"
export ANTHROPIC_SMALL_FAST_MODEL="claude-haiku-4-5-20251001"
export ANTHROPIC_DEFAULT_SONNET_MODEL="claude-sonnet-4-6"
export ANTHROPIC_DEFAULT_OPUS_MODEL="claude-opus-4-6"
export ANTHROPIC_DEFAULT_HAIKU_MODEL="claude-haiku-4-5-20251001"
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
```

Or persist inside `~/.claude/settings.json` under `"env"`:

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://127.0.0.1:18080",
    "ANTHROPIC_AUTH_TOKEN": "tensorfold",
    "ANTHROPIC_MODEL": "claude-sonnet-4-6",
    "ANTHROPIC_SMALL_FAST_MODEL": "claude-haiku-4-5-20251001",
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"
  }
}
```

### C. `model-router` (`lmr` & `lo`)

1. **Immediate compatibility without modifying `model-router`:**
   Because the server implements `GET /api/tags`, `GET /api/ps`, `POST /api/show`, and `POST /api/chat`, `lo` and `lmr` can probe residency and dispatch directly over HTTP against port `18080`. If matching an existing `model-router/src/table.rs` tag (such as `qwen3.8:27b-mlx`), include `--alias qwen3.8:27b-mlx` when launching `scripts/serve.sh`:
   ```bash
   export OLLAMA_HOST="http://127.0.0.1:18080"
   export LMR_OLLAMA_ADDR="127.0.0.1:18080"

   lo --check
   lo -m qwen4 -s "Be concise." "List 3 benefits of 2048-aligned GDN snapshots."
   # With --alias qwen3.8:27b-mlx + table entry match:
   lmr route --output json "Write a binary search in Rust"
   ```

2. **Optional `model-router/src/table.rs` entry (for native `qwen4:35b-a3b` / `qwen4` routing):**
   Add the alias `--alias qwen4:35b-a3b` on `serve.sh` and register its `Model` entry in `MODELS` inside `table.rs` (ordered by `CATEGORIES`: `[classify, codegen, debug, extract, instruct, reason, review, summarize]`) once benchmarked on your local-model-bench suite.

### D. `frontier_harness` `tb256` `TokenSampler` Client Snippet

Minimal HTTP `TokenSampler` adapter for `frontier_harness.decode.TwoPhaseDecodeController`:

```python
import json
import urllib.request

class TensorFoldTokenSampler:
    def __init__(self, base_url: str = "http://127.0.0.1:18080/v1", model: str = "qwen4") -> None:
        self.url = f"{base_url.rstrip('/')}/completions"
        self.model = model

    def sample(
        self,
        prompt_ids: list[int],
        max_tokens: int,
        stop_token_ids: list[int],
        seed: int,
        temperature: float,
    ) -> tuple[list[int], list[float], str]:
        payload = {
            "model": self.model,
            "prompt": prompt_ids,
            "max_tokens": int(max_tokens),
            "stop_token_ids": [int(t) for t in stop_token_ids],
            "temperature": float(temperature),
            "seed": int(seed),
            "return_token_ids": True,
            "logprobs": 1,
        }
        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        choice = data["choices"][0]
        return (
            [int(t) for t in choice["token_ids"]],
            [float(lp) for lp in choice["logprobs"]["token_logprobs"]],
            str(choice["finish_reason"]),
        )
```
