#!/bin/bash
# Full DEEP training run (cached SHuBERT features -> fusion -> ByT5) on one GPU.
# Submit from the repository root:  sbatch cluster/train_deep.sbatch
# Other seeds:  sbatch --export=ALL,SEED=1 cluster/train_deep.sbatch
# Use courses-gpu if your class account has it (up to 24 h); otherwise gpu.
#SBATCH --job-name=deep-train
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=corrigan.pas@northeastern.edu

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

# Hugging Face cache (ByT5 and its GPU kernels) and uv locations, all on scratch.
export HF_HOME=/scratch/$USER/hf
export UV_CACHE_DIR=/scratch/$USER/uv-cache
export UV_PYTHON_INSTALL_DIR=/scratch/$USER/uv-python
export UV_LINK_MODE=copy
export PATH="$HOME/.local/bin:$PATH"  # where the uv installer puts uv

echo "host $(hostname), job $SLURM_JOB_ID, seed ${SEED:-0}, started $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv

SEED=${SEED:-0}
uv run python -m asl_translate.models.train_deep --device cuda --seed "$SEED" --epochs 15

echo "finished $(date)"