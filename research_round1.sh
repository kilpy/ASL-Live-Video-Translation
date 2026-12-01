#!/usr/bin/env bash
# Round 1: one seed, MediaPipe. Each line is one experiment.
R="uv run python -m asl_translate.models.research --source mediapipe --seed 0"
run() { echo "=== $1 $(date +%H:%M) ==="; PYTHONUNBUFFERED=1 $R --name "$@" 2>&1 | grep -a --line-buffered -v -E "Warning|warn\(|Fetching|run_backward|return Variable|Loading weights|^\s*$"; }
run r1_base
run r1_base_beam --beam 4 --no_repeat 3
run r1_base_aug --augment --beam 4 --no_repeat 3
run r1_tf_aug --encoder transformer --enc_layers 4 --augment --beam 4 --no_repeat 3
run r1_mla_aug --encoder mla --enc_layers 4 --latent 64 --augment --beam 4 --no_repeat 3
run r1_t5s --decoder hf --pretrained t5-small --lr 5e-4 --epochs 100 --beam 4 --no_repeat 3
run r1_t5s_aug --decoder hf --pretrained t5-small --lr 5e-4 --epochs 100 --augment --beam 4 --no_repeat 3
run r1_flant5s_aug --decoder hf --pretrained google/flan-t5-small --lr 5e-4 --epochs 100 --augment --beam 4 --no_repeat 3
run r1_bart_aug --decoder hf --pretrained facebook/bart-base --lr 1e-4 --epochs 100 --augment --beam 4 --no_repeat 3
echo "=== ROUND 1 DONE $(date +%H:%M) ==="
