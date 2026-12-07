# ASL Live Video Translation

ASL-to-text translation from recorded webcam or video clips (CS6170 capstone).

## Commands
- `uv sync` installs deps (Python 3.12, pinned in `.python-version`)
- `uv run pytest` runs tests
- `uv run ruff check .` lints
- `uv run python -m asl_translate.capture` webcam smoke test
- `scripts/build_demo_macos.sh` builds `dist/ASL Translation.app`; `.venv/bin/python -m asl_translate.desktop` launches the same app from a terminal. See the README desktop demo section for Tk, assets, SHuBERT setup and permissions.
- Select Baseline, DEEP (general), or DEEP (sports), then record or choose a 0.5–30 second video. Enable **Show pipeline** before processing to review detections and DEEP crops; baseline attention is approximate, not word alignment.

- `uv run python -m asl_translate.data annotations` fetches How2Sign annotations
- `uv run python -m asl_translate.eda` writes `reports/eda/`
- `uv run python -m asl_translate.models.train --approach BASELINE --subset sports --pose_estimator rtmw --device cuda` trains BASELINE on a `sports_*` subset
- `uv run python -m asl_translate.models.research --name NAME [variant flags]` one research run (encoders gru/transformer/mla, scratch or pretrained HF decoder, `--augment`, `--beam`, `--min_distinct`); `--retrieval` scores grounding; `./research_final.sh` reproduces the final comparison
- `uv run python -m asl_translate.models.research_report` writes `reports/research/final_report.md`
- `uv run python -m asl_translate.models.export --name RUN --source mediapipe` writes `models/BASELINE_PLUS/<source>/model.pt` in the demo branch's checkpoint format (`models.infer.Translator`); research weights are `research.pt`
- Pretrain on the full set, then fine-tune: `--data full --source openpose --layout mediapipe --ce 0 --nce 1 --select last`, then `--source mediapipe --vocab openpose --init models/research/<pretrain>/openpose/seed_0/research.pt` (see `research_pretrain.sh`)
- `uv run python -m asl_translate.keypoints download|convert` builds the full-dataset `openpose` source from How2Sign's own keypoints
- `uv run python -m asl_translate.models.wordspot train --device cuda --seeds 0 1 2` trains the pose→word spotter (~4 min on GPU; weak sentence-level labels, LSE pooling over time); `report` writes `reports/wordspot/`; `live --words technique,body,help` is the webcam demo (SPACE records a clip, idle scores the last 3 s)
- `uv run python -m asl_translate.samples` shows aligned validation excerpts and their MediaPipe landmarks in `reports/samples/` (git-ignored: signers' faces)

## Layout
- `src/asl_translate/` package code; `models/baseline.py` (BASELINE, and the shared pose GRU encoder), `models/classical.py` (CLASSICAL), `models/train.py`
- `src/asl_translate/desktop.py`, `demo_inference.py`, and `cameras.py` implement the desktop UI, inference and camera selection; `scripts/asl_demo_launcher.swift` is the macOS launcher.
- `configs/config.yaml` shared `data` block, pluggable `encoders`/`decoders`, and the CLASSICAL, BASELINE and DEEP approaches that pair them
- `tests/` pytest tests
- `data/`, `models/`, `runs/` git-ignored datasets, weights and experiment outputs
- `deliverables/` course submissions; the Experiment Card in `Architecture_Seminar.pdf` is the spec

## Notes
- The HMM fallback in the Experiment Card is dropped. The three architectures are CLASSICAL (RNN decoder), BASELINE (transformer decoder) and DEEP.
- The macOS app, checkpoints, preprocessing assets and sample videos are git-ignored and must be provisioned locally; see README. DEEP output and preprocessing remain experimental. The app does not provide streaming translation.
- Dev machine: Windows 11, RTX 3080. PyTorch comes from the cu128 index (`pyproject.toml`); run one GPU job at a time, since two or more overflow the 10 GB card and slow to a crawl.
- On the sports subset one fixed sentence scores ~2 val BLEU, so always report that floor, chrF, distinct-output share and retrieval next to BLEU.
- System Python is 3.14, which MediaPipe/PyTorch don't support. Always go through `uv run`.
