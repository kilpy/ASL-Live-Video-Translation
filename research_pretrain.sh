#!/usr/bin/env bash
# Contrastive pretraining on all How2Sign sentences (OpenPose mapped to MediaPipe's layout),
# then fine-tuning on the sports subset (MediaPipe), vs the same fine-tuning from scratch.
R="uv run python -m asl_translate.models.research"
log() { grep -a --line-buffered -v -E "Warning|warn\(|Fetching|run_backward|return Variable|^\s*$"; }
PT="--data full --source openpose --layout mediapipe --augment --epochs 20 --eval_every 5 --select last --seed 0"
echo "=== pt_nce $(date +%H:%M) ==="; PYTHONUNBUFFERED=1 $R --name pt_nce $PT --ce 0 --nce 1 2>&1 | log
echo "=== pt_joint $(date +%H:%M) ==="; PYTHONUNBUFFERED=1 $R --name pt_joint $PT --ce 1 --nce 0.5 2>&1 | log
FT="--source mediapipe --vocab openpose --augment --nce 0.5 --beam 4 --no_repeat 3 --min_distinct 0.5"
for seed in 0 1 2; do
  echo "=== ft_from_nce seed $seed $(date +%H:%M) ==="; PYTHONUNBUFFERED=1 $R --name ft_from_nce --seed $seed $FT --init models/research/pt_nce/openpose/seed_0/research.pt 2>&1 | log
  echo "=== ft_from_joint seed $seed $(date +%H:%M) ==="; PYTHONUNBUFFERED=1 $R --name ft_from_joint --seed $seed $FT --init models/research/pt_joint/openpose/seed_0/research.pt 2>&1 | log
  echo "=== ft_scratch seed $seed $(date +%H:%M) ==="; PYTHONUNBUFFERED=1 $R --name ft_scratch --seed $seed $FT 2>&1 | log
done
echo "=== RETRIEVAL $(date +%H:%M) ==="
for name in ft_from_nce ft_from_joint ft_scratch; do for seed in 0 1 2; do
  $R --retrieval --name $name --source mediapipe --seed $seed 2>&1 | grep -a --line-buffered '"top1"'
done; done
echo "=== PRETRAIN DONE $(date +%H:%M) ==="
