#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

echo "[1/6] Checking the AutoDL base environment"
python - <<'PY'
import sys
try:
    import torch
except ImportError as exc:
    raise SystemExit(
        "PyTorch is missing. Select an AutoDL PyTorch image first, then rerun "
        "deploy/install_autodl.sh") from exc

if sys.version_info < (3, 8) or sys.version_info >= (3, 11):
    print("WARNING: Python 3.8-3.10 is recommended for this legacy CUDA extension.")
print("Python:", sys.version.split()[0])
print("PyTorch:", torch.__version__)
print("PyTorch CUDA:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
if torch.version.cuda is None:
    raise SystemExit("The installed PyTorch is CPU-only; use a CUDA AutoDL image.")
PY

echo "[2/6] Installing Python dependencies"
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r deploy/requirements-autodl.txt

echo "[3/6] Installing the CUDA-matched spconv wheel when needed"
if ! python -c "import spconv.pytorch, cumm" >/dev/null 2>&1; then
    SPCONV_PACKAGE="$(python - <<'PY'
import torch
cuda = (torch.version.cuda or "").split(".")
if len(cuda) < 2:
    raise SystemExit("Cannot determine the CUDA version used by PyTorch")
print("spconv-cu" + cuda[0] + cuda[1])
PY
)"
    echo "Installing ${SPCONV_PACKAGE}"
    python -m pip install "${SPCONV_PACKAGE}"
fi

echo "[4/6] Installing V2X-MACE/SCOPE in editable mode"
python -m pip install -e . --no-deps

echo "[5/6] Compiling native extensions for this server"
python v2xvit/utils/setup.py build_ext --inplace
python -m pip install -v --no-build-isolation ./centerformer/det3d/models/ops

echo "[6/6] Running environment and module checks"
python deploy/preflight.py
echo "Installation complete. Next: edit a mace_*.yaml dataset path and run deploy/train_autodl.sh."
