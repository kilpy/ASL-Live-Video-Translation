#!/bin/bash
# SHuBERT preprocessing steps 1-5 (signer crop, MediaPipe, face/hand crops, body pose) on CPUs.
# Submit from the SHuBERT folder:  sbatch preprocess_array.sbatch
# Reruns skip clips that already have outputs, so resubmitting resumes.
#SBATCH --job-name=prep
#SBATCH --partition=short
#SBATCH --array=0-99%40
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
P=/scratch/$USER/ASL-Live-Video-Translation/data/interim

python run_shubert_pipeline.py --steps 1-5 \
  --clips $P/clips/train --work $P/shubert_work/train \
  --shubert none --dino_face weights/face_dinov2_checkpoint.pth \
  --dino_hand weights/hands_dinov2_checkpoint.pth \
  --face_task weights/face_landmarker.task --hand_task weights/hand_landmarker.task \
  --shard "$SLURM_ARRAY_TASK_ID" --num_shards 100
