#!/bin/bash
# SHuBERT preprocessing step 6 (DINOv2 face and hand features) on GPUs, after steps 1-5.
# Submit from the SHuBERT folder:  sbatch dino_gpu.sbatch
#SBATCH --job-name=dino
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --array=0-3
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export TORCH_HOME=/scratch/$USER/torch-hub
P=/scratch/$USER/ASL-Live-Video-Translation/data/interim

python run_shubert_pipeline.py --steps 6 \
  --clips $P/clips/train --work $P/shubert_work/train \
  --shubert none --dino_face weights/face_dinov2_checkpoint.pth \
  --dino_hand weights/hands_dinov2_checkpoint.pth \
  --face_task weights/face_landmarker.task --hand_task weights/hand_landmarker.task \
  --shard "$SLURM_ARRAY_TASK_ID" --num_shards 4
