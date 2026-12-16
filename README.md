# ASL Live Video Translation

ASL-to-English sentence translation from video, developed toward real-time webcam use. Two
approaches are implemented:

- **Baseline:** a pose GRU encoder and Transformer decoder on MediaPipe landmarks.
- **DEEP:** frozen [SHuBERT](https://arxiv.org/abs/2411.16765) features (from DINOv2 face and hand
  crops plus body pose) combined by a learned fusion layer, decoded to English by a fine-tuned
  ByT5-small.

## Setup

Install [uv](https://docs.astral.sh/uv/), then run from the repository root:

```bash
uv sync
uv run python -m asl_translate.models.train --smoke
```

The smoke run downloads public annotations and a small feature subset, verifies their checksums,
trains on 50 sentences, and evaluates on 10 validation sentences. Internet access is needed; a
Hugging Face account is not required.

## Key commands

```bash
# Train and evaluate on the full MediaPipe train and validation partitions
uv run python -m asl_translate.models.train --device cpu

# Download and train with another published pose source
uv run python -m asl_translate.data download --pose_estimator rtmw --splits train val
uv run python -m asl_translate.models.train --pose_estimator rtmw

# Run tests and lint
uv run pytest
uv run ruff check .
```

### Desktop demo

The app runs on macOS with Python 3.12, Tkinter and the model assets below. The app and model
weights are **not included in Git**: each teammate needs a local checkout, environment and
the assets from the team. The built app is a launcher tied to its checkout, not a portable release.

1. Run `uv sync` as above, then check Tkinter with `.venv/bin/python -c 'import tkinter; print(tkinter.TkVersion)'`.
   If it fails, install a Tk-enabled Python 3.12 (such as the [python.org macOS installer](https://www.python.org/downloads/macos/))
   and create the environment with `uv venv --python /path/to/python3.12 .venv`, followed by `uv sync`.
2. Obtain the baseline checkpoint from the team and put it at `models/BASELINE/full/seed_0/model.pt`.
   MediaPipe's `models/holistic_landmarker.task` is downloaded on first use if absent.
3. Install Apple's command line developer tools (`xcode-select --install`), run
   `scripts/build_demo_macos.sh`, and open `dist/ASL Translation.app`. Keep it in `dist/`.
   Alternatively launch with `.venv/bin/python -m asl_translate.desktop`.

Allow camera access when prompted to use live capture. Select a model and use
**Start recording** / **Stop recording**. Recordings are limited to 30 seconds and are processed
after stopping. To translate an existing clip, select a model and choose **Choose video…**;
videos must be between 0.5 and 30 seconds long. This also works without a camera. The preview
shows the camera, while the chosen file is processed in the background. The preview is mirrored;
the model receives the original image. If the camera is
unavailable, use **Switch / retry camera** to retry or select another camera by name; another
app may be using the device. You can also use `--camera 1` or `--device cpu` at launch. Tkinter must be available in the Python
environment. The launcher log is `logs/desktop-app.log`.

Enable **Show pipeline** before recording or selecting a video to review the actual
input's detections after processing. The live preview uses a separate MediaPipe tracker;
DEEP's recording review also shows its face and hand crops alongside its own detections. For the baseline, select an output
word to see its approximate attention peak; this is not a sign-to-word alignment. Recordings remain
in memory, while DEEP's temporary video and intermediate files are removed after processing.

For DEEP, obtain these additional files from the team (preserve the directory structure):

```text
models/DEEP/full/seed_0/{model.pt,build.json}       # DEEP (general)
models/DEEP/sports_ft_full/seed_0/{model.pt,build.json}
models/shubert/shubert_state_dict.pt
models/yolov8n.pt
models/byt5-small/config.json
```

DEEP also needs the original
[SHuBERT preprocessing checkout](https://github.com/ShesterG/SHuBERT) with a separate Python
environment and its face/hand DINO and MediaPipe weights. Set `ASL_SHUBERT_ROOT` to that checkout
and, if needed, `ASL_SHUBERT_PYTHON` to its interpreter; the demo also finds a checkout at
`.venv/shubert-source`. Its Python environment must have the preprocessing dependencies from
SHuBERT's [installation guide](https://github.com/ShesterG/SHuBERT/blob/main/QUICKSTART.md);
those upstream environment files were designed for a different platform and may need adaptation
on macOS. The checkout's `weights/` must contain `face_dinov2_checkpoint.pth`,
`hands_dinov2_checkpoint.pth`, `face_landmarker.task`, and `hand_landmarker.task`. DINO weights
are available from the SHuBERT authors' linked Drive folder. A local DINOv2 checkout at
`$ASL_SHUBERT_ROOT/dinov2` avoids downloading its code at runtime. The demo uses the OpenCV
decord substitute in `cluster/shubert/decord_shim` and adjusts upstream DINO inference for MPS/CPU.
The tested checkout revisions are SHuBERT `cc1929326075bfbad7ad73159b2acf84356059bb` and
DINOv2 `7764ea0f912e53c92e82eb78a2a1631e92725fc8`. When using the clickable app, environment
variables must be available to the app process; the default checkout path avoids that requirement.
The working Mac preprocessing environment uses MediaPipe 0.10.21, NumPy 1.26.4,
OpenCV 4.11, Ultralytics 8.3.107, timm 1.0.15, PyTorch 2.15 and torchvision 0.29.2.
Setting it up from scratch on another machine has not yet been validated.

DEEP preprocessing and output quality still need to be compared against the exact training
pipeline before relying on its translations. The models can generate plausible but incorrect
sentences; always rehearse using representative signs.

Set `ASL_DATA_ROOT` to store data elsewhere. Configuration and dataset revisions are in
[configs/config.yaml](configs/config.yaml); checksums are in [data/manifest.json](data/manifest.json).
Training records run details in [reports/results.jsonl](reports/results.jsonl). CPU runs are
reproducible; results on accelerated devices can vary slightly.

## Data

The processed [How2Sign feature dataset](https://huggingface.co/datasets/ASL-Live-Video-Translation/how2sign-realigned-mediapipe)
is based on full frontal videos and realigned sentence timings. How2Sign is licensed for
non-commercial research use (CC BY-NC 4.0).

Load the Parquet features with Hugging Face Datasets (`uv sync --group parquet`):

```python
from datasets import load_dataset

dataset = load_dataset(
    "ASL-Live-Video-Translation/how2sign-realigned-mediapipe",
    "rtmw",  # or "mediapipe", "vitpose", or "dwpose"
)
train = dataset["train"]
validation = dataset["validation"]
test = dataset["test"]  # not available for mediapipe
```

Pass `split="train"`, `"validation"`, or `"test"` to load a single split. Rows contain a sentence
ID, `signer_id`, landmark coordinates, and detection flags; ViTPose, RTMW, and DWPose also include
confidence scores. Signer IDs are inferred from the number before `-rgb_front` in the sentence ID;
video counts match the How2Sign paper's [supplementary table](https://openaccess.thecvf.com/content/CVPR2021/supplemental/Duarte_How2Sign_A_Large-Scale_CVPR_2021_supplemental.pdf)
for validation and test, and differ by one training video. The paper does not document the filename
convention explicitly. A `signers.csv` file also maps published sentence IDs to these codes.
Translation text is not included. The pose sources use different landmark layouts, so
train a separate model for each.

For the Sports and Fitness dataset, use `load_dataset(..., "sports_mediapipe", split="train")`;
the other configurations are `sports_vitpose`, `sports_rtmw`, and `sports_dwpose`. These include
train, validation, and test splits, sentence text, and source and feature frame rates.

To generate features, prepare the data and run extraction (the test split is opt-in):

```bash
export ASL_DATA_ROOT=/path/to/data  # optional; may be on an external drive
uv run python -m asl_translate.data
uv run python -m asl_translate.data videos --splits train val test
uv run python -m asl_translate.features extract --pose_estimator mediapipe vitpose rtmw dwpose --splits train val
```

The `videos` command caches the pinned source ZIPs under `raw/`; repeat it to resume downloads.
Extraction uses each cached video for all selected estimators, running them sequentially and
skipping features already saved for each. New extractions keep every other source frame and save
the source and feature frame rates. Existing 15 fps extractions need a new data root. Without
cached ZIPs, videos are streamed. The default
split lists are still the filtered baseline subset. Use `--offset` and `--limit` for chunks;
run again without them to record the completed split.
For RTMW or DWPose, install `uv sync --group rtm` and place `yolox-tiny.onnx` and
`rtmw.onnx` or `dwpose.onnx` in `models/` (or set `ASL_RTM_MODEL_DIR`). The model files are
`end2end.onnx` in the official [detector](https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_tiny_8xb8-300e_humanart-6f3252f9.zip),
[RTMW](https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/rtmw-dw-l-m_simcc-cocktail14_270e-256x192_20231122.zip), and
[DWPose](https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-s_simcc-ucoco_dw-ucoco_270e-256x192-3fd922c8_20230728.zip) archives.
For ViTPose, install `uv sync --group vitpose`, download the [pose and detector weights](https://huggingface.co/JunkyByte/easy_ViTPose/tree/e83805274e89428969355ec4afffcbc413e79188),
and set `ASL_VITPOSE_MODEL` and `ASL_VITPOSE_DETECTOR` to their paths. OpenPose requires its
[executable and models](https://github.com/CMU-Perceptual-Computing-Lab/openpose/blob/master/doc/installation/0_index.md),
configured with `ASL_OPENPOSE_BIN` and `ASL_OPENPOSE_MODELS`.

The Sports and Fitness workflow uses the pinned [topic tables](https://doi.org/10.34810/DATA693).
Install its optional runtimes together and run:

```bash
uv sync --group rtm --group vitpose --group parquet
uv run python -m asl_translate.sports --download-topics --topics data/sports_fitness/source --video-index /path/to/video_index.json --output data/sports_fitness/candidates
uv run --group rtm --group vitpose python -m asl_translate.sports_extract extract --candidates data/sports_fitness/candidates --video-index /path/to/video_index.json --output data/sports_fitness/processed --cache data/sports_fitness/cache
uv run python -m asl_translate.sports_extract finalize --candidates data/sports_fitness/candidates --video-index /path/to/video_index.json --output data/sports_fitness/processed
uv run --group parquet python -m asl_translate.sports_extract export-parquet --candidates data/sports_fitness/candidates --video-index /path/to/video_index.json --output data/sports_fitness/processed
uv run python -m asl_translate.models.train --sports-root data/sports_fitness/processed --pose_estimator rtmw
```

This workflow checks 50 decoded source frames and 10 words, excludes uncertain topics, uses at
most 10 GB for its single-worker local video cache, and preserves per-sentence source and feature
frame rates. It streams selected videos from pinned archives and prefetches the next video when
there is room in the cache. Use `--max-videos 1` for a pilot. It requires the four model runtimes and weights
described above. Extraction settings and input hashes are pinned for safe resumption.
After export, `sports_extract stage-release` prepares a reviewable Hugging Face release; use
`sports_extract publish` with the dataset ID and pinned parent revision to publish it.

### DEEP features and splits

DEEP reads cached SHuBERT features (one `(12 layers, frames, 768)` array per sentence) from
`data/interim/shubert_cluster/`. These were produced on the Explorer cluster: clips cut at 15 fps
(`asl_translate.clips`), SHuBERT's preprocessing for crops, landmarks, and DINOv2 features
(`cluster/shubert/`), then SHuBERT itself via a plain-PyTorch port of the original fairseq model
(`asl_translate.shubert_features`, weights in `models/shubert/shubert_state_dict.pt`).

- **Full training set (`all_train`):** every How2Sign train sentence; 29,297 of 31,165 had usable
  video (the rest come from videos missing in the mirror, or have timestamps past the video's end).
- **Sports and Fitness (`sports_*`):** split lists built by `asl_translate.make_sports_splits` from
  `sports/metadata.csv` in the processed dataset (commit `cc13431f`): 4,080 train, 315 validation,
  366 test. No Sports validation sentence appears in the full training set.

## Results

One command regenerates the final report's results tables (Sections 7 and 8) from a fresh clone. It
reads the saved Sports validation predictions in `reports/final/`, so it needs no GPU, weights or
dataset:

```bash
uv run python -m asl_translate.final_table
```

It writes `reports/final/results.md`. See the module's docstring for rebuilding the predictions and
BLEURT scores. The report is in `deliverables/final_report/`; the model card, release plan,
monitoring plan and threat model are in `deliverables/`.

All scores are validation BLEU (lowercased, tokenized text). DEEP decodes with beam search (width 4)
and blocks repeated 10-byte sequences; the checkpoint with the best validation BLEU is kept.

**1,000-word validation subset (298 sentences)**

| Run | Train | BLEU | Mean confidence | Device | Commit |
|---|---:|---:|---:|---|---|
| Baseline smoke | 50 | 0.00 | 0.09 | CPU | `e60575c` |
| Baseline full, seed 0 | 1,994 | 1.29 | 0.46 | CPU | `ad04be0` |
| DEEP, 1,000-word subset (3 seeds) | 1,994 | 1.56 ± 0.21 | — | H200 | see `results.jsonl` |
| DEEP, all How2Sign, seed 0 | 29,297 | 14.81 | — | H200 | see `results.jsonl` |

The baseline rows are MediaPipe runs, not results for the other pose sources. Seeds 1 and 2 of the
all-How2Sign DEEP model reached similar scores (seed 2: 13.62); see `results.jsonl`.

**Sports and Fitness validation (315 sentences), DEEP, 3 seeds each**

| Setting | BLEU (mean ± SD) |
|---|---|
| All-How2Sign model, no Sports training (zero-shot) | 10.02 ± 0.55 |
| Fine-tuned on Sports, all weights (lr 2e-5, 16 epochs) | **10.58 ± 0.44** |
| Fine-tuned on Sports, LoRA rank 16 on q/k/v/o (lr 1e-4, 16 epochs) | 10.45 ± 0.37 |

Fine-tuning improved every seed over its own zero-shot score, by about half a point; full
fine-tuning and LoRA are indistinguishable. Per-run details are in
[reports/sports_runs.csv](reports/sports_runs.csv), summarized in
[reports/sports_summary.md](reports/sports_summary.md); training curves are in `reports/curves/`.

### DEEP: what made the difference

- **Training data was the biggest factor.** Moving from the 1,994-sentence subset to all 29,297
  How2Sign train sentences raised validation BLEU from 1.56 to about 14, on the same 298 validation
  sentences. On the small subset, the model overfit within about 40 epochs.
- **Decoding mattered at low scores.** Greedy decoding fell into repetition loops ("be able to be
  able to …"); beam search with repeated-sequence blocking raised the same small-subset checkpoints
  from 0.34 to 1.56 BLEU with no retraining.
- **Decoder input dropout was essential.** Hiding 30% of ByT5's previous bytes during training
  forces it to use the video. Without it, the decoder memorized sentences from their prefixes on
  small data, and on the full data, BLEU stayed below 2 while the run with dropout passed 7 by
  epoch 18.
- **Full fine-tuning beat LoRA on the full data,** while LoRA matched full fine-tuning when only
  specializing to Sports. A rank-4 LoRA on the small subset plateaued near 0.9 BLEU.
- **BLEU takes off late.** In every full-data run, BLEU stayed flat for 15–20 epochs before rising
  quickly, while validation loss fell steadily; early stopping on BLEU with a 10-epoch patience
  cut one run off before its rise, so final runs use a fixed 40-epoch budget.
- **The model favors SHuBERT's middle layers.** After Sports fine-tuning, layers 3–5 carry the
  largest fusion weights (about 0.12–0.18 each) and the last three almost none, from an even start
  of about 0.083 per layer.

## Trained weights

The best models are shared with the team in Google Drive (folder `asl_models_share`; ask a team
member for access). Each run folder holds `model.pt` (weights) and `build.json` (how to rebuild the
model); keep them together, in the same `models/` layout as this repository.

| Folder | Trained on | Validation BLEU |
|---|---|---|
| `models/DEEP/all_full/seed_0` | All How2Sign train (29,297 sentences) | 14.81 (1,000-word subset) |
| `models/DEEP/sports_ft_full/seed_0` | Above, fine-tuned on Sports train (4,080) | 11.08 (Sports, 315) |
| `models/shubert/shubert_state_dict.pt` | SHuBERT weights for the PyTorch port | — |

To translate validation sentences with a model (features must be in `data/interim/shubert_cluster/`):

```bash
uv run python -m asl_translate.models.predict_deep --run_dir models/DEEP/sports_ft_full/seed_0 --subset sports
```

The weights derive from How2Sign (CC BY-NC 4.0) and SHuBERT; share them within the team only.

## Limitations

The dataset shares signers across splits, and some sentence text repeats across splits. Missing
source videos and out-of-range segments leave gaps in the extracted features. The vocabulary filter
and selection of whole videos also limit the baseline's training data. Training evaluates validation;
the test split is reserved for final evaluation.

For DEEP specifically: checkpoints are selected by maximum validation BLEU over many checks, so
validation scores are slightly optimistic, and test-set results are still to come. Features made by
the cluster pipeline differ from features made on a Mac for the same clips (correlation 0.5–0.99 per
clip), although both train equally well; live inference should use the same pipeline as training.
The final DEEP runs were started with uncommitted changes (`dirty: true` in `results.jsonl`); their
settings are recorded in each result line. The baseline has not yet been trained on the full
How2Sign set, so the two approaches' best results use different amounts of training data.
