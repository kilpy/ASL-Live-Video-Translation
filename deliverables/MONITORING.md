# Monitoring plan

Written December 14, 2026 for the `final-report` tag. Week 12 covered this in class only. **The checks
are designed and their reference values computed, but they are not running in the app.** The app
stores no video or captions, so monitoring would keep daily counts and averages only.

## Checks

| Check | Reference (Sports validation, n = 315) | Alert |
|---|---|---|
| Frames with at least one hand detected | 0.984 (lowest signer 0.978) | Daily mean below 0.95 |
| Mean confidence, deep model (before Sports fine-tuning) | 0.651 (signer range 0.609 to 0.706) | CUSUM alarm, either direction |
| Distinct captions | 100% deep; 1 in 315 for a collapsed model | Below 90% |
| Clips refused (no hands, too short) | Not measured yet | Doubles week over week |
| Time per clip, deep model, Mac demo | 22 to 30 s (6 demo clips) | Above 45 s |

Hand detection is measured on the MediaPipe pose features in `reports/final/groups.csv`.

## Drift signal

A two-sided cumulative sum (CUSUM; see Gama et al., 2014) on the daily means of hand detection and
confidence, with slack 0.5 SD and alarm at 5 SD. There are no labels in use, so this detects a change
in input or behavior, not a drop in accuracy.

## What an alarm leads to

1. Rule out the camera, the lighting and the preprocessing version.
2. If the shift persists, ask for consented, labeled clips (at least 30 per signer) and score them.
3. **Retrain** if a signer group falls below 75% of the pooled BLEU, or if detection drift persists
   after step 1. On our own validation data four of five signers already fall below 75%
   (see `reports/final/results.md`), so this trigger has fired for the current model.

## Feedback loop to watch

Signers may adapt to the model (slower signing, English word order, no fingerspelling). That shows
up as confidence rising with no model change. Treat it as a reason to review, not as an improvement.
