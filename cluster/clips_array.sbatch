#!/bin/bash
# Cut sentence clips for all of How2Sign's training split, in parallel by video.
# Submit from the repository root:  sbatch cluster/clips_array.sbatch
# Each array task handles 1/100 of the videos; reruns skip clips that already exist.
#SBATCH --job-name=clips
#SBATCH --partition=short
#SBATCH --array=0-99%40
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export UV_CACHE_DIR=/scratch/$USER/uv-cache UV_PYTHON_INSTALL_DIR=/scratch/$USER/uv-python
export UV_LINK_MODE=copy HF_HOME=/scratch/$USER/hf PATH="$HOME/.local/bin:$PATH"

uv run python -m asl_translate.clips --split all_train \
  --shard "$SLURM_ARRAY_TASK_ID" --num_shards 100
