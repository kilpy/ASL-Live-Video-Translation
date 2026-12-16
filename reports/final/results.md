# Final results, Sports and Fitness validation

n = 315 sentences from 30 videos. Storyboard B slice: n = 143 sentences with a word outside the Sports training vocabulary (86 with a word unseen in all of How2Sign train). Mean ± sample SD over seeds.

| System | Seeds | BLEU | BLEU, slice B | BLEURT | BLEURT, slice B | Mean conf. | Distinct % |
|---|---|---|---|---|---|---|---|
| Constant sentence (ignores the video) | 1 | 2.12 | 1.97 | 0.351 | 0.329 | 1.000 | 0.3 |
| Baseline: pose GRU, Transformer decoder | 3 | 2.00 ± 0.36 | 1.93 ± 0.33 | 0.338 ± 0.008 | 0.319 ± 0.006 | 0.274 ± 0.058 | 88.5 ± 13.0 |
| Baseline + augmentation, beam 4 | 3 | 2.28 ± 0.55 | 2.23 ± 0.27 | 0.341 ± 0.006 | 0.316 ± 0.008 | 0.327 ± 0.062 | 61.6 ± 15.2 |
| Deep: SHuBERT, ByT5 (no Sports fine-tuning) | 3 | 10.02 ± 0.55 | 8.42 ± 0.51 | 0.433 ± 0.007 | 0.412 ± 0.010 | 0.651 ± 0.011 | 100.0 ± 0.0 |
| Deep: SHuBERT, ByT5 (Sports fine-tuned), BLEU from the training log | 3 | 10.58 ± 0.44 | not scored | not scored | not scored | not scored | not scored |
| Deep, LoRA rank 16, BLEU from the training log | 3 | 10.45 ± 0.37 | not scored | not scored | not scored | not scored | not scored |

Week 7 targets: BLEURT >= 0.35 and confident-error rate <= 10%. Captions shown by the threshold that meets 10% on the tune half, counted on the report half (n = 163):

| System | Wrong / shown, by seed | Correct %, all captions | Wrong % if every caption is shown | ECE raw | ECE calibrated | Confidence vs sentence BLEU (Spearman) |
|---|---|---|---|---|---|---|
| Constant sentence (ignores the video) | 0/0 | 0.3 | 99.4 | 0.994 | 0.006 | nan |
| Baseline: pose GRU, Transformer decoder | 0/0, 0/0, 0/0 | 0.5 ± 0.4 | 99.8 ± 0.4 | 0.274 ± 0.065 | 0.007 ± 0.000 | 0.08 ± 0.06 |
| Baseline + augmentation, beam 4 | 0/0, 0/0, 0/0 | 0.8 ± 1.2 | 98.8 ± 1.6 | 0.319 ± 0.060 | 0.008 ± 0.009 | 0.03 ± 0.04 |
| Deep: SHuBERT, ByT5 (no Sports fine-tuning) | 1/3, 2/7, 0/1 | 21.9 ± 2.2 | 78.1 ± 2.5 | 0.430 ± 0.016 | 0.074 ± 0.025 | 0.62 ± 0.02 |

## By group: Deep: SHuBERT, ByT5 (no Sports fine-tuning)

Mean of 3 seeds; 95% intervals from 2,000 resamples of whole videos (seed 0).

| Group | n | Videos | BLEU | 95% CI | BLEURT | 95% CI | Mean conf. | Note |
|---|---|---|---|---|---|---|---|---|
| All | 315 | 30 | 10.02 | [7.63, 12.47] | 0.433 | [0.419, 0.450] | 0.651 |  |
| Slice B: word unseen in Sports train | 143 | 27 | 8.42 | [5.61, 11.30] | 0.412 | [0.394, 0.431] | 0.648 |  |
| All words seen in Sports train | 172 | 29 | 11.58 | [8.44, 14.40] | 0.451 | [0.433, 0.473] | 0.653 |  |
| Signer 1 | 39 | 4 | 4.36 | [2.62, 5.27] | 0.395 | [0.355, 0.425] | 0.609 | few videos |
| Signer 2 | 58 | 5 | 6.78 | [5.16, 8.50] | 0.436 | [0.414, 0.473] | 0.631 |  |
| Signer 3 | 86 | 10 | 5.88 | [4.31, 7.37] | 0.398 | [0.376, 0.423] | 0.636 |  |
| Signer 5 | 82 | 9 | 21.05 | [17.40, 23.77] | 0.490 | [0.466, 0.510] | 0.706 |  |
| Signer 8 | 50 | 6 | 6.67 | [4.88, 8.99] | 0.427 | [0.412, 0.446] | 0.639 |  |
| 10-20 words | 165 | 28 | 10.65 | [7.51, 13.89] | 0.437 | [0.419, 0.458] | 0.653 |  |
| Over 20 words | 150 | 29 | 9.38 | [6.89, 12.12] | 0.429 | [0.415, 0.446] | 0.648 |  |
