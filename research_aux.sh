#!/usr/bin/env bash
# Auxiliary objectives on top of the final improved recipe. MediaPipe, 3 seeds, val + retrieval only
# (test stays untouched). Compare against the existing `final` mediapipe runs.
BASE="--source mediapipe --augment --beam 4 --no_repeat 3 --min_distinct 0.5"
run() { echo "=== $1 seed $2 $(date +%H:%M) ==="; PYTHONUNBUFFERED=1 uv run python -m asl_translate.models.research --name "$1" --seed "$2" $BASE "${@:3}" 2>&1 | grep -a --line-buffered -v -E "Warning|warn\(|Fetching|run_backward|return Variable|^\s*$"; }
for seed in 0 1 2; do
  run aux_rec $seed --rec 1
  run aux_nce $seed --nce 0.5
  run aux_ae $seed --ae 1
  run aux_vae $seed --rec 1 --nce 0.5
done
echo "=== RETRIEVAL $(date +%H:%M) ==="
for name in aux_rec aux_nce aux_ae aux_vae; do for seed in 0 1 2; do
  uv run python -m asl_translate.models.research --retrieval --name $name --source mediapipe --seed $seed 2>&1 | grep -a --line-buffered '"top1"'
done; done
echo "=== AUX DONE $(date +%H:%M) ==="
