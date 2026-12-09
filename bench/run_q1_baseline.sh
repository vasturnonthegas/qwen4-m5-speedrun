#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

DEFAULT_MODEL="/Users/taj/.cache/huggingface/hub/models--vkhrystych--Qwen4-35B-A3B-M5-Speedrun/snapshots/ba5acde144264957250c071c111432b37c4c3bde"
if [[ -d "$DEFAULT_MODEL" ]]; then
  MODEL="$DEFAULT_MODEL"
else
  MODEL="vkhrystych/Qwen4-35B-A3B-M5-Speedrun"
fi
PORT="18101"
PHASE="all"

usage() {
  cat <<'EOF'
Usage: ./bench/run_q1_baseline.sh [options]

Options:
  --model PATH_OR_ID   Model snapshot directory or HF repo ID
  --port PORT          Isolated server port (default: 18101)
  --phase P            Phase to run: all | 1 | 2 | 3 | 4 (default: all)
  -h, --help           Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --phase) PHASE="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

PY="$REPO_ROOT/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  PY="/Users/taj/projs/qwen4-m5-speedrun/.venv/bin/python"
fi

LOCK_DIR="/tmp/m5_gpu_bench.lock"

run_locked_gpu() {
  local label="$1"
  shift
  (
    while ! mkdir "$LOCK_DIR" 2>/dev/null; do sleep 3; done
    trap 'rmdir "$LOCK_DIR" 2>/dev/null || true' EXIT INT TERM
    export M5_GPU_LOCK_HELD=1
    echo "==> [$label] Acquired $LOCK_DIR"
    "$@"
    echo "==> [$label] Finished; releasing $LOCK_DIR"
  )
}

run_phase_1() {
  local cmd="$REPO_ROOT/scripts/serve.sh --mode sweet-spot --model '$MODEL' --port $PORT -- --snapshot-dir none"
  run_locked_gpu "Phase 1: Mode B (sweet-spot)" \
    "$PY" "$REPO_ROOT/bench/run_bench.py" \
      --name q1_mode_b_sweet_spot \
      --port "$PORT" \
      --skip-ppl \
      --parity-check \
      --notes "Q1 M5 Max MacBook Pro Mode B sweet-spot baseline (macOS 26.6.2, top_k=7 alpha=0, 2-bit ALS GPU PLE, R16 v3 MTP)" \
      --cmd "$cmd"
}

run_phase_2() {
  local cmd="$REPO_ROOT/scripts/serve.sh --mode turbo --model '$MODEL' --port $PORT -- --snapshot-dir none"
  run_locked_gpu "Phase 2: Mode C (turbo)" \
    "$PY" "$REPO_ROOT/bench/run_bench.py" \
      --name q1_mode_c_turbo \
      --port "$PORT" \
      --skip-ppl \
      --parity-check \
      --notes "Q1 M5 Max MacBook Pro Mode C turbo baseline (macOS 26.6.2, top_k=6 alpha=0, 2-bit ALS GPU PLE, R16 v3 MTP)" \
      --cmd "$cmd"
}

run_phase_3() {
  run_locked_gpu "Phase 3: Exact 492-token Teacher-Forced PPL" bash -c '
    set -euo pipefail
    export PYTHONPATH="'"$REPO_ROOT"'/engine${PYTHONPATH:+:$PYTHONPATH}"
    "'"$PY"'" "'"$REPO_ROOT"'/bench/mlx_ppl.py" \
      --model-dir "'"$MODEL"'" \
      --topk-a0 0 \
      --save-ref "'"$REPO_ROOT"'/results/q1_ppl_topk8_ref.npz" \
      --out "'"$REPO_ROOT"'/results/q1_ppl_topk8_ref.json"
    "'"$PY"'" "'"$REPO_ROOT"'/bench/mlx_ppl.py" \
      --model-dir "'"$MODEL"'" \
      --topk-a0 7 \
      --ref "'"$REPO_ROOT"'/results/q1_ppl_topk8_ref.npz" \
      --out "'"$REPO_ROOT"'/results/q1_ppl_mode_b.json"
    "'"$PY"'" "'"$REPO_ROOT"'/bench/mlx_ppl.py" \
      --model-dir "'"$MODEL"'" \
      --topk-a0 6 \
      --ref "'"$REPO_ROOT"'/results/q1_ppl_topk8_ref.npz" \
      --out "'"$REPO_ROOT"'/results/q1_ppl_mode_c.json"
  '
}

run_phase_4() {
  run_locked_gpu "Phase 4: Per-Stage Metal 4 Roofline Profiler" \
    "$PY" "$REPO_ROOT/bench/roofline_profiler.py" \
      --model-dir "$MODEL" \
      --out "$REPO_ROOT/results/q1_roofline_m5_mbp.json"
}

case "$PHASE" in
  all)
    run_phase_1
    run_phase_2
    run_phase_3
    run_phase_4
    ;;
  1) run_phase_1 ;;
  2) run_phase_2 ;;
  3) run_phase_3 ;;
  4) run_phase_4 ;;
  *) echo "Invalid --phase '$PHASE' (expected all|1|2|3|4)" >&2; exit 1 ;;
esac
