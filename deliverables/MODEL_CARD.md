# Model Card: Sign Language Translation Assistant, DEEP

Sections follow Mitchell et al. (2019), *Model Cards for Model Reporting*, FAT* '19, Section 4. https://doi.org/10.1145/3287560.3287596

Evaluation type: exploratory (Barocas et al., 2021). Every rate carries its count. All results below
are printed by `uv run python -m asl_translate.final_table`.

## 1. Model details
- Team: Brent Garey, Bhargav Singapuri, Ashley Wu, and Paschal Corrigan
- Date and version: December 14, 2026, v1 (final). v0 (November 10) described the Week 8 baseline.
- Model type: frozen DINOv2 and SHuBERT features from face and hand crops and body pose, a trained
  fusion layer (weighted sum of SHuBERT's 12 layers), and ByT5-small fine-tuned to write English.
- Two checkpoints: **DEEP (general)**, trained on 29,297 How2Sign sentences, and **DEEP (sports)**,
  the same model fine-tuned on 4,080 Sports and Fitness sentences.
- Training: AdamW, batch 32, learning rate 1e-4 (2e-5 for fine-tuning), 30% decoder input dropout,
  label smoothing 0.2, checkpoint chosen by validation BLEU. Beam search, width 4. Training commits
  `83ff418`, `e7ab173` (general) and `1e35178` (sports), started with uncommitted changes.
- License: How2Sign is CC BY-NC 4.0. Weights are shared within the team only.
- Questions: open an issue on the repository.

## 2. Intended use
- Primary use: research on translating one signed sentence at a time, sports and fitness instruction.
- Primary users: the project team and its originator. The signer checks the caption; a non-signing
  reader acts on it.
- Out of scope: medical, legal, employment or emergency settings; use in place of an interpreter;
  anyone who does not know they are recorded; general conversation; live continuous signing.

## 3. Factors
- Relevant: signer, skin tone, gender, ASL variety, lighting, camera, background, fingerspelling.
- Evaluated: signer, and whether the sentence has a word outside the Sports training vocabulary (the
  Storyboard B slice). How2Sign has no per-clip label for skin tone, gender or age, and we did not
  infer them from video.

## 4. Metrics
- BLEU (lowercased, tokenized), used to choose checkpoints.
- BLEURT-20-D3. Target: at least 0.35. One fixed sentence scores 0.351, so this target is too low.
- Confident-error rate: share of shown captions with BLEURT below 0.5. Target: at most 10%.
- Uncertainty: sample SD over 3 seeds; 95% bootstrap intervals over whole videos (B = 2000, seed 0).

## 5. Evaluation data
- How2Sign Sports and Fitness validation: 315 sentences, 30 source videos, 5 signers, all of whom
  also appear in training. The test split has not been used for DEEP.
- Processed data revision `cc13431f`; source videos `aipieces/How2Sign` at `1231830f`.

## 6. Training data
- How2Sign train split, 29,297 of 31,165 sentences with usable video, re-aligned captions.

## 7. Quantitative analyses

| Model | Seeds | BLEU | BLEURT | Confident errors / shown (report half, n = 163 per seed) |
|---|---|---|---|---|
| DEEP (general) | 3 | 10.02 ± 0.55 | 0.433 ± 0.007 | 3/11 |
| DEEP (sports) | 3 | 10.58 ± 0.44 | not scored | not scored |
| Baseline | 3 | 2.00 ± 0.36 | 0.338 ± 0.008 | 0 shown |
| One fixed sentence | – | 2.12 | 0.351 | 0 shown |

DEEP (general) by group, mean of 3 seeds:

| Group | n | BLEU | 95% interval | BLEURT | 95% interval |
|---|---|---|---|---|---|
| Slice B: word unseen in Sports training | 143 | 8.42 | [5.61, 11.30] | 0.412 | [0.394, 0.431] |
| All words seen | 172 | 11.58 | [8.44, 14.40] | 0.451 | [0.433, 0.473] |
| Signer 1 (4 videos, too few to conclude) | 39 | 4.36 | [2.62, 5.27] | 0.395 | [0.355, 0.425] |
| Signer 2 | 58 | 6.78 | [5.16, 8.50] | 0.436 | [0.414, 0.473] |
| Signer 3 | 86 | 5.88 | [4.31, 7.37] | 0.398 | [0.376, 0.423] |
| Signer 5 | 82 | 21.05 | [17.40, 23.77] | 0.490 | [0.466, 0.510] |
| Signer 8 | 50 | 6.67 | [4.88, 8.99] | 0.427 | [0.412, 0.446] |

Main finding: quality depends strongly on the signer. Signer 5 scores three to five times the BLEU
of the others. Intersections (signer by slice) are too small to report.

## 8. Ethical considerations
- About 78% of captions are wrong by our criterion while reading fluently. The signer is misquoted
  and bears most of the cost.
- Confidence averages 0.65 with 22% correct. It ranks captions (Spearman 0.62 with sentence BLEU) but
  must not be read as a probability.
- Bias by skin tone, ASL variety and recording conditions is likely and unmeasured.

## 9. Caveats and recommendations
- DEEP (sports) needs its validation predictions saved and scored before any release decision.
- Features made on a Mac differ from the cluster's (per-clip correlation 0.5 to 0.99).
- The app accepts input that is not signing; see `THREAT_MODEL.md`.
- Next data to collect: consented recordings from new signers, especially darker-skinned signers and
  users of Black ASL, on ordinary webcams.
