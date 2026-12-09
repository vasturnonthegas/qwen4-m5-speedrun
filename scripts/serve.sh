#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

MODE="sweet-spot"
MODEL="vkhrystych/Qwen4-35B-A3B-M5-Speedrun"
PORT="18080"
HOST="127.0.0.1"
CONTEXT="8192"
ALIASES=()
MEM_GB=""
PREFILL_STEP="2048"
SPILL_GIB="4.0"
SNAPSHOT_DIR=""
THINKING_BUDGET=""
EXTRA_ARGS=()

usage() {
  cat <<'EOF'
Usage: ./scripts/serve.sh [options] [-- extra tensorfold serve args]

Modes:
  --mode sweet-spot   (default) Mode B: 268.2 tok/s avg | 16/16 quality | PPL 4.997 (-1.98%) | top_k=7 (alpha=0) | GPU PLE
  --mode turbo        Mode C: 294.7 tok/s avg (354 tok/s peak) | 15/16 | PPL 5.127 | top_k=6 (alpha=0) | GPU PLE
  --mode lossless     Mode A: 257.8 tok/s avg | 16/16 | 0.00% PPL delta (requires 4-bit PLE checkpoint + R16 v3 MTP)

Options:
  --model ID_OR_PATH    Hugging Face repo ID or local checkpoint dir (default: vkhrystych/Qwen4-35B-A3B-M5-Speedrun)
  --host HOST           Bind address (default: 127.0.0.1)
  --port PORT           HTTP port (default: 18080)
  --context N           Context length (default: 8192)
  --alias NAME          OpenAI/Anthropic model alias (repeatable; default: qwen4)
  --mem-gb GB           Override TENSORFOLD_MEMORY_LIMIT_GB (default: auto ~78% of unified RAM, e.g. 37.4 on 48 GB Mac)
  --prefill-step N      Prefix cache & prefill grid step in tokens (default: 2048)
  --spill-gib GB        Persistent session snapshot disk budget in GiB (default: 4.0)
  --snapshot-dir DIR    Directory for persistent prefix snapshots (default: ~/.cache/tensorfold/prefix-snapshots)
  --thinking-budget N   Server-side default thinking budget in tokens (0: unset)
  -h, --help            Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --context) CONTEXT="$2"; shift 2 ;;
    --alias) ALIASES+=("$2"); shift 2 ;;
    --mem-gb) MEM_GB="$2"; shift 2 ;;
    --prefill-step) PREFILL_STEP="$2"; shift 2 ;;
    --spill-gib) SPILL_GIB="$2"; shift 2 ;;
    --snapshot-dir) SNAPSHOT_DIR="$2"; shift 2 ;;
    --thinking-budget) THINKING_BUDGET="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    --) shift; EXTRA_ARGS+=("$@"); break ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

if [[ ${#ALIASES[@]} -eq 0 ]]; then
  ALIASES=("qwen4")
fi

# Pick Python interpreter (worktree-friendly: honor TENSORFOLD_PYTHON / QWEN4_PYTHON / TF_PYTHON, local .venv, or shared git common-dir .venv)
PY=""
if [[ -z "${TENSORFOLD_PYTHON:-}" && -n "${QWEN4_PYTHON:-}" ]]; then
  TENSORFOLD_PYTHON="$QWEN4_PYTHON"
fi
if [[ -z "${TENSORFOLD_PYTHON:-}" && -n "${TF_PYTHON:-}" ]]; then
  TENSORFOLD_PYTHON="$TF_PYTHON"
fi
if [[ -n "${TENSORFOLD_PYTHON:-}" && -x "${TENSORFOLD_PYTHON}" ]]; then
  PY="${TENSORFOLD_PYTHON}"
elif [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
  PY="$REPO_ROOT/.venv/bin/python"
else
  COMMON_GIT_DIR="$(git -C "$REPO_ROOT" rev-parse --git-common-dir 2>/dev/null || true)"
  if [[ -n "$COMMON_GIT_DIR" ]]; then
    COMMON_ROOT="$(cd "$REPO_ROOT/$COMMON_GIT_DIR/.." 2>/dev/null || cd "$COMMON_GIT_DIR/.." 2>/dev/null || true; pwd)"
    if [[ -n "$COMMON_ROOT" && -x "$COMMON_ROOT/.venv/bin/python" ]]; then
      PY="$COMMON_ROOT/.venv/bin/python"
    fi
  fi
fi
if [[ -z "$PY" && -x "$HOME/.local/share/uv/tools/tensorfold/bin/python" ]]; then
  PY="$HOME/.local/share/uv/tools/tensorfold/bin/python"
elif [[ -z "$PY" ]]; then
  PY="$(command -v python3)"
fi

# Ensure optional C/GCD PLE helper library is compiled inside this worktree if clang is present
FAST_PLE_DYLIB="$REPO_ROOT/engine/tensorfold/families/qwen4_exp/libfast_ple.dylib"
if [[ ! -f "$FAST_PLE_DYLIB" && -f "$REPO_ROOT/csrc/fast_ple.c" ]] && command -v clang >/dev/null 2>&1; then
  clang -O3 -mcpu=native -shared -fPIC -o "$FAST_PLE_DYLIB" "$REPO_ROOT/csrc/fast_ple.c" || true
fi

# Auto-size memory budget (37.4 GiB on 48 GB Macs, ~78% of RAM on larger Macs)
if [[ -z "$MEM_GB" ]]; then
  TOTAL_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 51539607552)"
  MEM_GB="$("$PY" -c "gb = $TOTAL_BYTES / (1024**3); print(f'{min(gb * 0.78, gb - 8.0):.1f}')")"
fi

export PYTHONPATH="$REPO_ROOT/engine${PYTHONPATH:+:$PYTHONPATH}"
export TENSORFOLD_MEMORY_LIMIT_GB="$MEM_GB"
export TF_FLASH_MTP="${TF_FLASH_MTP:-10}"
export TF_MTP_DEPTH_MODE="${TF_MTP_DEPTH_MODE:-r16_adaptive}"
export TF_MTP_PRIOR="${TF_MTP_PRIOR:-0.88,0.81,0.77,0.76,0.74,0.71,0.68,0.65,0.62,0.60,0.58,0.55}"
export TF_MTP_TOPK="${TF_MTP_TOPK:-8}"

case "$MODE" in
  sweet-spot|mode-b|b)
    export TF_NGRAM_HOST="${TF_NGRAM_HOST:-0}"
    export TF_WIRE_LIMIT_GB="${TF_WIRE_LIMIT_GB:-32.0}"
    export TF_R14_TOPK_A0="${TF_R14_TOPK_A0:-7}"
    LABEL="Mode B — Sweet-Spot (top_k=7 alpha=0, GPU 2-bit ALS PLE, 16/16, PPL 4.997)"
    ;;
  turbo|mode-c|c)
    export TF_NGRAM_HOST="${TF_NGRAM_HOST:-0}"
    export TF_WIRE_LIMIT_GB="${TF_WIRE_LIMIT_GB:-32.0}"
    export TF_R14_TOPK_A0="${TF_R14_TOPK_A0:-6}"
    LABEL="Mode C — Max-Speed Turbo (top_k=6 alpha=0, GPU 2-bit ALS PLE, up to 354 tok/s)"
    ;;
  lossless|mode-a|a)
    export TF_WIRE_LIMIT_GB="${TF_WIRE_LIMIT_GB:-32.0}"
    unset TF_R14_TOPK_A0 || true
    LABEL="Mode A — 100% Lossless (top_k=8, 0 target weight changes)"
    ;;
  *)
    echo "Unknown --mode '$MODE'. Expected: sweet-spot | turbo | lossless" >&2
    exit 1
    ;;
esac

ALIAS_ARGS=()
for a in "${ALIASES[@]}"; do
  ALIAS_ARGS+=(--alias "$a")
done

CMD_ARGS=(
  --host "$HOST"
  --port "$PORT"
  "${ALIAS_ARGS[@]}"
  --context "$CONTEXT"
  --parallel 1
  --prefill-step "$PREFILL_STEP"
  --spill-gib "$SPILL_GIB"
  --no-update-check
)
if [[ -n "$SNAPSHOT_DIR" ]]; then
  CMD_ARGS+=(--snapshot-dir "$SNAPSHOT_DIR")
fi
if [[ -n "$THINKING_BUDGET" ]]; then
  CMD_ARGS+=(--thinking-budget "$THINKING_BUDGET")
fi

echo "==> Launching Qwen4-35B-A3B Super-Stack"
echo "    Mode:      $LABEL"
echo "    Model:     $MODEL"
echo "    OpenAI:    http://${HOST}:${PORT}/v1 (aliases: ${ALIASES[*]})"
echo "    Anthropic: http://${HOST}:${PORT}/v1/messages"
echo "    Prefill:   ${PREFILL_STEP}-token grid | Spill: ${SPILL_GIB} GiB"
echo "    Mem Cap:   ${TENSORFOLD_MEMORY_LIMIT_GB} GiB | Context: ${CONTEXT}"

exec "$PY" -m tensorfold serve "$MODEL" "${CMD_ARGS[@]}" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
