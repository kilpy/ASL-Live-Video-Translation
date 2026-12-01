#!/usr/bin/env bash
# Round 2: scale data. Train on all 24,298 How2Sign sentences (OpenPose), score on sports val (260).
R="uv run python -m asl_translate.models.research --data full --source openpose --seed 0"
run() { echo "=== $1 $(date +%H:%M) ==="; PYTHONUNBUFFERED=1 $R --name "$@" 2>&1 | grep -a --line-buffered -v -E "Warning|warn\(|Fetching|run_backward|return Variable|Loading weights|^\s*$"; }
run r2_full_base_aug --augment --beam 4 --no_repeat 3 --epochs 80 --eval_every 2 --patience 12
run r2_full_t5s_aug --decoder hf --pretrained t5-small --lr 3e-4 --augment --beam 4 --no_repeat 3 --epochs 40 --eval_every 2 --patience 8
echo "=== ROUND 2 DONE $(date +%H:%M) ==="
