# Improving BASELINE on the How2Sign Sports subset

All numbers: sentence-level ASL-to-English translation from pose keypoints, How2Sign Sports and Fitness subset (4,080 train / 315 val / 366 test sentences, ≥10 words, ≥50 source frames). Mean ± sd over 3 seeds. Recipes were chosen on val with MediaPipe seed 0; test was scored once per final model and never used for choices. Checkpoints are chosen on val greedy BLEU among those whose outputs are ≥50% distinct, because BLEU alone prefers collapsed checkpoints that emit nearly the same sentence for every clip (same rule for both recipes).

## Key findings

1. **The original BASELINE recipe is at the constant-sentence floor**: test BLEU 1.46 ± 0.17 vs a floor of 1.49; only 6/12 runs beat it.
2. **Improved recipe** (same architecture + pose augmentation + beam 4 with trigram blocking + collapse-aware checkpoint selection): test BLEU 1.83 ± 0.19 (+26%), above the floor in 11/12 runs, and ahead on every pose estimator.
3. **Both recipes use the video**: sentence retrieval top-1 1.2% (improved) / 1.3% (original) vs 0.32% chance; median rank ≈ 75 of 315 vs ≈158 by chance. The BLEU gain comes from decoding and regularization; grounding is about the same.
4. **Pose estimator does not matter at this scale**: MediaPipe, ViTPose, RTMW and DWPose are within seed noise of each other.
5. **What did not help** (single runs): Transformer and multi-head latent attention encoders, a wider model, higher dropout/label smoothing, pretrained T5-small (fluent but wrong-topic output; overfits in ~5 epochs), and 6× more general How2Sign data.
6. **Translations are still not usable**: outputs are fluent sports-instruction English with occasional topic words (e.g. 'line', 'false cast' for a fishing clip). Published How2Sign results without large-scale pretraining are also in the low single digits.

## Reference points

- **Constant-sentence floor**: always output *“so what you want to do is you want to make sure that you can ollie high enough to get onto whatever you're getting onto”* (the training sentence that scores best on val): val BLEU 2.12 / chrF 20.0; test BLEU 1.49 / chrF 19.4. A model below this has not learned to use the video.
- **Retrieval chance**: top-1 = 1/315 = 0.32%, top-10 = 3.2%, median rank ≈ 158.

## Final comparison: original recipe vs improved recipe

| Estimator | Recipe | Val BLEU | Val chrF | Test BLEU | Test chrF | Distinct outputs | Retrieval top-1 % | Top-10 % | Median rank |
|---|---|---|---|---|---|---|---|---|---|
| mediapipe | original | 1.69 ± 0.12 | 19.44 ± 0.82 | 1.56 ± 0.11 | 19.05 ± 0.76 | 84.47 ± 10.60% | 1.16 ± 0.40 | 9.74 ± 0.84 | 80 |
| mediapipe | **improved** | 2.28 ± 0.45 | 19.53 ± 0.69 | 1.82 ± 0.29 | 18.59 ± 0.64 | 61.60 ± 12.42% | 1.69 ± 0.84 | 10.47 ± 0.45 | 76 |
| vitpose | original | 1.79 ± 0.24 | 20.67 ± 0.38 | 1.28 ± 0.12 | 19.62 ± 0.30 | 85.10 ± 18.17% | 1.06 ± 0.54 | 8.57 ± 0.45 | 73 |
| vitpose | **improved** | 2.70 ± 0.05 | 20.21 ± 0.13 | 1.91 ± 0.17 | 19.47 ± 0.40 | 43.17 ± 5.71% | 0.84 ± 0.30 | 7.83 ± 1.33 | 76 |
| rtmw | original | 1.76 ± 0.33 | 20.67 ± 0.90 | 1.57 ± 0.12 | 20.08 ± 0.47 | 84.93 ± 16.03% | 1.48 ± 0.30 | 9.10 ± 1.88 | 76 |
| rtmw | **improved** | 2.34 ± 0.27 | 20.45 ± 0.71 | 1.77 ± 0.13 | 19.54 ± 0.69 | 56.60 ± 5.39% | 1.06 ± 0.30 | 9.21 ± 2.37 | 74 |
| dwpose | original | 1.76 ± 0.25 | 20.65 ± 0.43 | 1.43 ± 0.15 | 19.82 ± 0.26 | 83.80 ± 19.10% | 1.37 ± 0.65 | 9.52 ± 1.18 | 72 |
| dwpose | **improved** | 2.41 ± 0.41 | 21.05 ± 0.37 | 1.84 ± 0.08 | 20.15 ± 0.40 | 57.17 ± 7.96% | 1.06 ± 0.15 | 9.52 ± 2.06 | 74 |
| **all 4** | original | 1.75 ± 0.25 | 20.36 ± 0.86 | 1.46 ± 0.17 | 19.64 ± 0.62 | 84.57 ± 16.32% | 1.27 ± 0.52 | 9.23 ± 1.29 | 75 |
| **all 4** | **improved** | 2.43 ± 0.37 | 20.31 ± 0.76 | 1.83 ± 0.19 | 19.44 ± 0.78 | 54.63 ± 10.83% | 1.16 ± 0.57 | 9.26 ± 1.96 | 75 |

## What was tried (MediaPipe, seed 0, val)

Single runs selected on greedy BLEU alone (before the distinct-output rule), so differences under ~0.5 BLEU are noise: re-running the chosen recipe unchanged gave 1.62 instead of 2.79 purely because a collapsed checkpoint won selection.

| Run | Change | Val BLEU | chrF | Distinct | Best epoch |
|---|---|---|---|---|---|
| r1_base | Original BASELINE recipe (GRU encoder, scratch decoder, greedy) | 1.83 | 14.1 | 7% | 5 |
| r1_base_beam | + beam 4, trigram blocking | 1.91 | 14.7 | 6% | 5 |
| r1_base_aug | + pose augmentation (chosen recipe) | 2.79 | 20.8 | 55% | 15 |
| r3_drop3 | chosen + dropout 0.3 | 2.60 | 19.1 | 56% | 15 |
| r3_drop3_ls2 | chosen + dropout 0.3, label smoothing 0.2 | 2.50 | 18.5 | 55% | 15 |
| r3_beam8 | chosen with beam 8 | 2.44 | 18.0 | 10% | 5 |
| r3_lr1e3 | chosen with learning rate 1e-3 | 2.04 | 19.8 | 24% | 5 |
| r3_wide | chosen, wider (d_model 384) | 1.28 | 18.6 | 42% | 25 |
| r1_tf_aug | Transformer encoder (4 layers) + augmentation | 2.51 | 19.7 | 38% | 10 |
| r1_mla_aug | Multi-head latent attention encoder + augmentation | 2.53 | 20.1 | 57% | 15 |
| r1_t5s | Pretrained T5-small fed pose embeddings | 0.98 | 16.3 | 55% | 20 |
| r1_t5s_aug | Pretrained T5-small + augmentation | 1.06 | 14.8 | 2% | 5 |
| r2_full_base_aug | chosen recipe trained on all 24,298 How2Sign sentences (OpenPose), scored on the 260 sports val sentences they cover (floor 1.97) | 2.34 | 18.4 | 18% | 2 |

## Auxiliary training objectives (MediaPipe, 3 seeds, val)

| Objective | Val BLEU | chrF | Distinct | Retrieval top-1 % | Top-10 % | Median rank |
|---|---|---|---|---|---|---|
| Improved recipe (no auxiliary loss) | 2.28 ± 0.45 | 19.53 ± 0.69 | 62% | 1.69 ± 0.84 | 10.47 ± 0.45 | 76 |
| + text→pose reconstruction | 2.01 ± 0.74 | 19.81 ± 0.36 | 60% | 1.80 ± 0.15 | 9.21 ± 2.55 | 89 |
| + clip/sentence contrastive shared space | 2.21 ± 0.75 | 20.24 ± 1.03 | 58% | 0.95 ± 0.45 | 11.75 ± 1.35 | 67 |
| + pose autoencoding | 2.25 ± 0.40 | 19.87 ± 0.62 | 51% | 1.48 ± 0.54 | 10.37 ± 1.82 | 73 |
| + reconstruction + contrastive (VAE-style) | 2.83 ± 0.21 | 19.40 ± 0.75 | 48% | 1.16 ± 0.54 | 9.21 ± 0.26 | 73 |

Reconstruction + contrastive gives the best BLEU, but its retrieval and output diversity are no better, so the gain is phrasing rather than grounding. The contrastive loss alone gives the best grounding (top-10 and median rank) with no BLEU gain. None of these is significant at 3 seeds.

## Example translations (improved recipe, MediaPipe seed 0, val)

- **ref:** i hope this becomes very popular here of late is the circle hooks now circle hooks has been used by japanese fishermen and longliners for years and years but in recent years they've developed lighter smaller in shore type hooks which are very well suited particularly to folks that are in to the hook and release type fishing
  **hyp:** you want to make sure that you have pants or a place where you can take a little bit deeper and then just like that you can throw it out of it and then you go out
- **ref:** this hook basically is designed to catch the fish in the corner of the mouth
  **hyp:** i am mike rosengart and this is a little bit more massage for a lot of times
- **ref:** now this type of hook when you get a bite you can't jerk the rod to set the hook
  **hyp:** hello my name is scott and i'm the owner of climb on indoor rock climbing gym in wilmington north carolina
- **ref:** you basically just reel down and get the line tight and the fish will take off and when he does he usually turns and this hook comes right in the corner of his mouth and it sort of acts really like a kind of like a bottle opener
  **hyp:** if you have a bad experience or you want to make sure that you can buy that line with a lot of false cast or a little bit of saying in a certain height or something like that if you are not going to be known
- **ref:** once you get it in there it is very difficult to remove this hook so if you catch a lot of fish when you hook up the fish you rarely ever lose them because of that particular mechanism
  **hyp:** you want to make sure that you have to be able to ollie and hit that you are going to be a little bit before you are trying to put your kite with your friends
