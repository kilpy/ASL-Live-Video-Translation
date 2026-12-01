#!/usr/bin/env bash
# Final: improved recipe vs original BASELINE recipe, 4 estimators x 3 seeds, val + one-time test,
# then sentence retrieval for every model. Recipe chosen in rounds 1-3 on MediaPipe seed 0 (val only).
FINAL_ARGS="--augment --beam 4 --no_repeat 3 ${FINAL_EXTRA:-}"
run() { echo "=== $1 $2 seed $3 $(date +%H:%M) ==="; PYTHONUNBUFFERED=1 uv run python -m asl_translate.models.research --name "$1" --source "$2" --seed "$3" --test --min_distinct 0.5 "${@:4}" 2>&1 | grep -a --line-buffered -v -E "Warning|warn\(|Fetching|run_backward|return Variable|Loading weights|^\s*$"; }
for s in mediapipe vitpose rtmw dwpose; do for seed in 0 1 2; do
  run final $s $seed $FINAL_ARGS
  run final_base $s $seed
done; done
echo "=== RETRIEVAL $(date +%H:%M) ==="
for name in final final_base; do for s in mediapipe vitpose rtmw dwpose; do for seed in 0 1 2; do
  uv run python -m asl_translate.models.research --retrieval --name $name --source $s --seed $seed 2>&1 | grep -a --line-buffered '"top1"'
done; done; done
echo "=== FINAL DONE $(date +%H:%M) ==="
