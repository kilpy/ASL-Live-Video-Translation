# BASELINE on the sports subsets (overnight)

Updated 2026-11-24 02:31. Up to 250 epochs, val BLEU every 5, early stop after 40 without improvement, seeds [0, 1, 2].

Val BLEU of the best checkpoint (selected on val, so slightly optimistic; the test split is untouched).

| Estimator | Seeds done | Val BLEU mean ± sd | Best seed BLEU | Mean best epoch |
|---|---|---|---|---|
| mediapipe | 3 | 2.02 ± 0.28 | 2.41 | 20 |
| vitpose | 3 | 1.78 ± 0.05 | 1.83 | 13 |
| rtmw | 3 | 1.86 ± 0.07 | 1.95 | 7 |
| dwpose | 3 | 1.89 ± 0.22 | 2.16 | 12 |

| Estimator | Seed | Val BLEU | Confidence | Best epoch | Epochs run | Minutes |
|---|---|---|---|---|---|---|
| mediapipe | 0 | 2.41 | 0.207 | 10 | 50 | 4.7 |
| mediapipe | 1 | 1.84 | 0.311 | 25 | 65 | 6.3 |
| mediapipe | 2 | 1.81 | 0.303 | 25 | 65 | 5.8 |
| vitpose | 0 | 1.79 | 0.275 | 20 | 60 | 6.0 |
| vitpose | 1 | 1.83 | 0.184 | 10 | 50 | 4.6 |
| vitpose | 2 | 1.71 | 0.208 | 10 | 50 | 4.6 |
| rtmw | 0 | 1.83 | 0.206 | 10 | 50 | 5.1 |
| rtmw | 1 | 1.95 | 0.180 | 5 | 45 | 4.2 |
| rtmw | 2 | 1.79 | 0.169 | 5 | 45 | 4.2 |
| dwpose | 0 | 1.61 | 0.202 | 10 | 50 | 5.3 |
| dwpose | 1 | 2.16 | 0.174 | 5 | 45 | 4.2 |
| dwpose | 2 | 1.89 | 0.257 | 20 | 60 | 5.5 |
