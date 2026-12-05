#!/bin/bash
# One-time setup of SHuBERT's preprocessing environment on Explorer (steps 1-6; no fairseq).
# Run from the SHuBERT folder, on a compute node or as a batch job:  bash setup_shubert_env.sh
#
# PyTorch (with its ~5 GB of CUDA libraries) is borrowed from the main project's environment
# through a .pth file instead of being copied, which is what made earlier attempts slow. This
# environment's own packages come first on the search path, so its pinned versions (MediaPipe
# 0.10.14, NumPy < 2) win over the main environment's. Packages that require PyTorch are installed
# with --no-deps (installers cannot see borrowed packages), with their other dependencies listed.
set -euo pipefail
export UV_CACHE_DIR=/scratch/$USER/uv-cache UV_PYTHON_INSTALL_DIR=/scratch/$USER/uv-python
export UV_LINK_MODE=copy UV_HTTP_TIMEOUT=120 PATH="$HOME/.local/bin:$PATH"
MAIN_SITE=$(ls -d /scratch/$USER/ASL-Live-Video-Translation/.venv/lib/python3.12/site-packages)

rm -rf .venv
uv venv .venv --python 3.12
source .venv/bin/activate
SITE=$(python -c "import site; print(site.getsitepackages()[0])")
echo "$MAIN_SITE" > "$SITE/main_project_env.pth"          # borrow torch + CUDA libraries
python -c "import torch; print('borrowed torch', torch.__version__)"

# MediaPipe, OpenCV and YOLO's dependencies (none of these require PyTorch).
uv pip install "numpy<2" opencv-python mediapipe==0.10.14 webvtt-py pandas tqdm pyyaml \
    matplotlib pillow requests scipy psutil py-cpuinfo seaborn
# Packages that list PyTorch as a requirement: no dependencies, since PyTorch is borrowed.
uv pip install --no-deps ultralytics==8.2.74 ultralytics-thop facenet-pytorch==2.6.0
uv pip install --no-deps "torchvision==0.26.0" --torch-backend=cu128

# Use the OpenCV-based decord stand-in, as on the Mac, so frames decode identically.
cat >> .venv/bin/activate << ACT
export PYTHONPATH="$PWD/decord_shim"
export YOLO_VERBOSE=False
ACT
source .venv/bin/activate

python -c "
import decord, mediapipe, ultralytics, torch, torchvision, numpy
print('ok', decord.__version__, 'torch', torch.__version__, 'torchvision', torchvision.__version__,
      'mediapipe', mediapipe.__version__, 'numpy', numpy.__version__)"