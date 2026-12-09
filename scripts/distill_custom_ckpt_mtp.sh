#!/usr/bin/env bash
# Self-distill / re-align Qwen4 Flash Next blk.40 (MTP head) in ~2 minutes on M5 Max
# for any post-trained Qwen4 MLX checkpoint (including local-model-bench outputs or adapters).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="${ROOT}/engine:${ROOT}/bench:${ROOT}/scripts/train_mtp_self_distill${PYTHONPATH:+:$PYTHONPATH}"
export MLX_MAX_OPS_PER_BUFFER="${MLX_MAX_OPS_PER_BUFFER:-200}"
export MLX_MAX_MB_PER_BUFFER="${MLX_MAX_MB_PER_BUFFER:-100000}"

if [[ -n "${QWEN4_PYTHON:-}" && -x "${QWEN4_PYTHON}" ]]; then
    PY="${QWEN4_PYTHON}"
elif [[ -x "${ROOT}/.venv/bin/python" ]]; then
    PY="${ROOT}/.venv/bin/python"
elif [[ -x "/Users/taj/projs/qwen4-m5-speedrun/.venv/bin/python" ]]; then
    PY="/Users/taj/projs/qwen4-m5-speedrun/.venv/bin/python"
else
    PY="$(command -v python3)"
fi

USE_LOCK=1
PASS_ARGS=()
for arg in "$@"; do
    case "$arg" in
        -h|--help)
            exec "$PY" "${ROOT}/scripts/train_mtp_self_distill/realign_custom_ckpt.py" --help
            ;;
        --no-gpu-lock)
            USE_LOCK=0
            ;;
        *)
            PASS_ARGS+=("$arg")
            ;;
    esac
done

LOCK_DIR="/tmp/m5_gpu_bench.lock"
if [[ "$USE_LOCK" -eq 1 ]]; then
    while ! mkdir "$LOCK_DIR" 2>/dev/null; do
        sleep 3
    done
    trap 'rmdir "$LOCK_DIR" 2>/dev/null || true' EXIT INT TERM
fi

"$PY" "${ROOT}/scripts/train_mtp_self_distill/realign_custom_ckpt.py" "${PASS_ARGS[@]}"
