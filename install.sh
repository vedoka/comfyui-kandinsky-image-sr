#!/usr/bin/env bash
# Creates venv/ next to this file with Kandinsky Image SR and its own torch.
# PYTHON picks the base interpreter (3.10 or newer); TORCH_INDEX the CUDA build.
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"

"$PYTHON" -m venv venv
venv/bin/python -m pip install --upgrade pip
venv/bin/python -m pip install torch --index-url "$TORCH_INDEX"
venv/bin/python -m pip install "git+https://github.com/kandinskylab/kandinsky-image-sr.git" truststore
venv/bin/python -c "import torch, kandinsky_image_sr; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
echo "Done. Restart ComfyUI."
