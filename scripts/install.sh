#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "==> Setting up Qwen4-35B-A3B M5 Max Super-Stack in $REPO_ROOT"

# 1. Resolve or create Python 3.13 environment with TensorFold v0.6.2 dependencies (MLX 0.32.x)
if [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
  PY="$REPO_ROOT/.venv/bin/python"
  echo "    Using existing local venv: $PY"
elif [[ -x "$HOME/.local/share/uv/tools/tensorfold/bin/python" ]]; then
  PY="$HOME/.local/share/uv/tools/tensorfold/bin/python"
  echo "    Found existing uv tensorfold environment: $PY"
else
  if ! command -v uv >/dev/null 2>&1; then
    echo "    Installing uv (https://docs.astral.sh/uv/)..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
  fi
  echo "    Creating .venv (Python 3.13) and installing upstream TensorFold v0.6.2 dependencies..."
  uv venv --python 3.13 "$REPO_ROOT/.venv"
  uv pip install --python "$REPO_ROOT/.venv/bin/python" \
    "git+https://github.com/ashhart/TensorFold.git@v0.6.2"
  PY="$REPO_ROOT/.venv/bin/python"
fi

# 2. Compile optional Apple Silicon C/GCD kernels (R08 libfast_ple + R12 libals_ple_quant)
if command -v clang >/dev/null 2>&1; then
  echo "==> Compiling C/GCD kernels for Apple Silicon (-O3 -mcpu=native)..."
  clang -O3 -mcpu=native -shared -fPIC \
    -o "$REPO_ROOT/engine/tensorfold/families/qwen4_exp/libfast_ple.dylib" \
    "$REPO_ROOT/csrc/fast_ple.c"
  clang -O3 -mcpu=native -shared -fPIC \
    -o "$REPO_ROOT/csrc/libals_ple_quant.dylib" \
    "$REPO_ROOT/csrc/als_ple_quant.c" -lm
  echo "    Built engine/tensorfold/families/qwen4_exp/libfast_ple.dylib"
  echo "    Built csrc/libals_ple_quant.dylib"
else
  echo "WARNING: clang not found. Install Xcode CLT (xcode-select --install) to enable R08 Host PLE C acceleration."
  echo "         GPU-resident Mode B/C (2-bit ALS PLE) works without clang!"
fi

# 3. Smoke-check imports
echo "==> Verifying Super-Stack imports..."
PYTHONPATH="$REPO_ROOT/engine" "$PY" -c "
import mlx.core as mx
import tensorfold
from tensorfold.families.qwen4_exp import certified_lmhead
from tensorfold.engine import hybrid_draft
info = mx.device_info() if hasattr(mx, 'device_info') else mx.metal.device_info()
print('    MLX:', mx.__version__, '| Device:', info.get('device_name'), '| Memory:', round(info.get('memory_size', 0)/1024**3, 1), 'GiB')
print('    Super-Stack import: OK')
"

echo ""
echo "Done! Launch the server with:"
echo "  ./scripts/serve.sh --mode sweet-spot"
