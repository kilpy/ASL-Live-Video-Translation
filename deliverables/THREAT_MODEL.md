# Threat model

Written December 14, 2026 for the `final-report` tag. Categories follow Papernot et al. (2018).

## Most likely threats

1. **Integrity at inference.** Input that is not a signed sentence (a bystander, idle hands, a frozen
   camera, bad light, or someone spoofing the signer) still yields a fluent caption. It needs no
   attacker skill, and the reader cannot detect it.
2. **Confidentiality and privacy of training data.** How2Sign has 11 signers. If weights were
   released, membership inference or memorized text could reveal whose signing was used. Weights
   therefore stay within the team.

Also considered: a tampered dataset or checkpoint (training-time integrity). Data files are checked
against SHA-256 hashes in `data/manifest.json`. Checkpoints load with `weights_only=True` in
`models/infer.py` and `demo_inference.py`, but have no committed hashes.

## Defense tested: the no-hands guard

`demo_inference.translate_baseline` refuses a clip when MediaPipe finds no hand in any frame. We ran
three Sports validation clips, each altered four ways, through the desktop app's baseline path
(December 14, 2026, CPU):

| Input | Refused | Captioned | Confidence |
|---|---|---|---|
| Original | 0 of 3 | 3 of 3 | 0.36, 0.42, 0.43 |
| Hands out of frame | **3 of 3** | 0 of 3 | none |
| 5% brightness | 1 of 3 | 2 of 3 | 0.30, 0.68 |
| Frozen on one frame | 0 of 3 | 3 of 3 | 0.60, 0.58, 0.42 |
| Played backwards | 0 of 3 | 3 of 3 | 0.39, 0.40, 0.32 |

The guard stops missing hands and nothing else. In two of three clips a frozen image
scored higher confidence than the real signing, so a confidence threshold would not stop it either. The next defense to add is a
motion check plus a minimum share of frames with hands.

The manifest check was also tested: a vocabulary file with one changed word was rejected.

## Privacy controls in place

- Recordings stay in memory; DEEP's temporary video and features are deleted after each clip.
- All models run locally; the desktop app calls no external API. The Gradio demo has an optional
  `--share` flag that opens a public link. Do not use it with a real signer.
