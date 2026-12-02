#!/bin/bash
# One-time setup of SHuBERT's preprocessing environment on Explorer (steps 1-6; no fairseq).
# Run on a compute node from the SHuBERT folder:  bash setup_shubert_env.sh
set -euo pipefail
export UV_CACHE_DIR=/scratch/$USER/uv-cache UV_PYTHON_INSTALL_DIR=/scratch/$USER/uv-python
export UV_LINK_MODE=copy UV_HTTP_TIMEOUT=300 PATH="$HOME/.local/bin:$PATH"

uv venv .venv --python 3.12
source .venv/bin/activate
# PyTorch for CUDA 12.8 (the GPU nodes' driver supports up to 12.8), then the rest.
uv pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0 torchvision
uv pip install "numpy<2" opencv-python mediapipe==0.10.14 ultralytics==8.2.74 webvtt-py \
    pandas tqdm pyyaml
uv pip install --no-deps facenet-pytorch==2.6.0   # imported but unused by clips_bbox.py

# Use the OpenCV-based decord stand-in, as on the Mac, so frames decode identically.
cat >> .venv/bin/activate << 'ACT'
export PYTHONPATH="$HOME/SHuBERT_PATH/decord_shim"
export YOLO_VERBOSE=False
ACT
sed -i "s|\$HOME/SHuBERT_PATH|$PWD|" .venv/bin/activate

python -c "import decord, mediapipe, ultralytics, torch; print('ok', decord.__version__, torch.__version__)"
