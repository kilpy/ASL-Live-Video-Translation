#!/usr/bin/env bash
# Round 3: tune the best recipe so far (GRU + augmentation + beam 4 + no-repeat 3), MediaPipe seed 0.
R="uv run python -m asl_translate.models.research --source mediapipe --seed 0 --augment --no_repeat 3"
run() { echo "=== $1 $(date +%H:%M) ==="; PYTHONUNBUFFERED=1 $R --name "$@" 2>&1 | grep -a --line-buffered -v -E "Warning|warn\(|Fetching|run_backward|return Variable|Loading weights|^\s*$"; }
run r3_drop3 --dropout 0.3 --beam 4
run r3_beam8 --beam 8
run r3_wide --d_model 384 --gru_hidden 192 --ff 768 --beam 4
run r3_drop3_ls2 --dropout 0.3 --label_smoothing 0.2 --beam 4
run r3_lr1e3 --lr 1e-3 --beam 4
echo "=== ROUND 3 DONE $(date +%H:%M) ==="
