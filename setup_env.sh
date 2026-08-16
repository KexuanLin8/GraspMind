#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${ENV_NAME:-graspmind}"
INSTALL_SIM="${INSTALL_SIM:-0}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! command -v conda >/dev/null 2>&1; then
    echo "ERROR: conda is required. Install Miniconda or Miniforge first." >&2
    exit 1
fi

eval "$(conda shell.bash hook)"
if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    conda env create -f "$SCRIPT_DIR/environment.yml" -n "$ENV_NAME"
fi
conda activate "$ENV_NAME"

python -m pip install --upgrade pip setuptools wheel
python -m pip install \
    torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 \
    --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r "$SCRIPT_DIR/requirements.txt"

if [ "$INSTALL_SIM" = "1" ]; then
    python -m pip install -r "$SCRIPT_DIR/requirements-simulation.txt"
fi

python "$SCRIPT_DIR/tests/verify_install.py"

echo
echo "Environment ready. Activate it with: conda activate $ENV_NAME"

