# Release plan

Final version, written December 14, 2026 for the `final-report` tag. Release Plan v0 (Week 10) was
discussed in class; no file or rehearsal log from that week is in the repository, so the rollback
below was rehearsed again and logged.

## Stages

| Stage | Audience | Status |
|---|---|---|
| 0. Research | The team and the originator, on held-out How2Sign clips | Current stage |
| 1. Supervised pilot | Consenting signers from Northeastern's ASL community, interpreter present | Not started; blocked by the gate |
| 2. Beta | Opt-in users in the Sports and Fitness setting | Not planned until captions are reliably understandable |

Never in scope: medical, legal, employment or emergency use, or use in place of an interpreter.

## Promotion gate (stage 0 to 1)

All must hold on Sports and Fitness validation, and then once on the untouched test split:

1. Confident-error rate at most 10%, counted on at least 100 shown captions.
2. BLEURT at least 0.35, and above the constant-sentence floor by more than 2 seed SDs.
3. Every signer group with n >= 30 scores at least 75% of the pooled BLEU (the fairness rule in the
   proposal's governance plan).
4. The app shows confidence, withholds captions below the threshold, and offers typing.

`uv run python -m asl_translate.final_table` prints every number needed for 1 to 3. The current
model fails 1, 3 and 4; see `reports/final/results.md`.

## Rollback

A release is one checkpoint plus the commit that loads it. To roll back, start the app with the
previous checkpoint, then translate the known input and compare with the known output.

```bash
uv run python -m asl_translate.demo --checkpoint models/BASELINE/full/seed_0/model.pt --input validation-2.mp4 --headless --device cpu
```

### Rehearsal log, December 14, 2026, 15:50 to 15:51 EST

Windows 11 development machine, CPU. Known input: `0oGfy530AuI_1-1-rgb_front` (4.4 s, Sports validation).

| Step | Checkpoint | Result | Time |
|---|---|---|---|
| 1. Log the known output | `BASELINE/full/seed_0` | "and again the same thing happens", confidence 0.42 | 17.4 s |
| 2. Release the candidate | `BASELINE_PLUS/mediapipe` | A different, longer caption, confidence 0.17 | 15.1 s |
| 3. Release a wrong file | `BASELINE_PLUS/vitpose` | Refused: "trained on vitpose landmarks; the demo extracts MediaPipe landmarks" | 9.5 s |
| 4. Roll back | `BASELINE/full/seed_0` | Same caption and confidence as step 1 | **16.9 s** |

Times cover the whole command, including start-up. The check confirms that the old release is back,
not that its caption is right (it is not). `BASELINE/full/seed_0` starts with SHA-256 `53a2a008`.
Not rehearsed: rolling back DEEP, whose weights are not on this machine.
