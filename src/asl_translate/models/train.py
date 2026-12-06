"""Train and evaluate one approach; log the result. The one command for the walkthrough:

    uv run python -m asl_translate.models.train --approach BASELINE --smoke

--smoke trains on a small published subset using the configured smoke settings.
Without it, trains on every extracted train sentence and evaluates on val. The test split is
never read here: it is used once, at the end of the project.
"""
import argparse
import hashlib
import json
import platform
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sacrebleu
import torch
from torch import nn
from torch.utils.data import DataLoader

from asl_translate.config import CONFIG_PATH, REPO_ROOT, get_device, load_config, set_seed
from asl_translate.data import (
    DataManager,
    annotation_path,
    build_vocab,
    load_annotations,
    manifest_key,
    read_manifest,
    sha256,
    tokenize,
    verify,
)
from asl_translate.models.seq2seq import Seq2Seq
from asl_translate.pose import SHOULDERS, folder

RESULTS = REPO_ROOT / "reports" / "results.jsonl"
PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
# Token units a decoder writes (its config's `units`): vocab.txt words, or characters for ByT5.
# ponytail: chars are latin-1 code points, not UTF-8 bytes; How2Sign text is ASCII after tokenize
SEPARATOR = {"words": " ", "chars": ""}


def vocabulary(units: str, data: dict) -> list[str]:
    """id -> token: the four specials, then the vocab.txt words or the 256 byte values."""
    tokens = ([chr(b) for b in range(256)] if units == "chars" else
              (data["processed"] / "splits" / "vocab.txt").read_text().split())
    return [PAD, BOS, EOS, UNK] + tokens


def pieces(text: str, units: str) -> list[str]:
    return list(text) if units == "chars" else text.split()


# ---------------------------------------------------------------- data


def vocab_file(source: str) -> str:
    """The `openpose` source is the full dataset (keypoints.py) and has its own larger vocabulary."""
    return "vocab_openpose.txt" if source == "openpose" else "vocab.txt"


def ensure_data(data: dict, smoke: bool, source: str = "mediapipe") -> list[Path]:
    """Fetch anything missing (annotations, splits, landmarks), then check every hash."""
    if not all(annotation_path(data, s).exists() for s in ("train", "val")):
        DataManager(data).download_annotations(update_manifest=False)
    processed = data["processed"]
    folders = [f"{folder(source, smoke)}/{split}" for split in ("train", "val")]
    needed = [processed / "splits" / vocab_file(source)] + [processed / f for f in folders]
    if source != "mediapipe":
        needed.append(processed / folder(source) / "metadata.json")
    if not all(p.exists() for p in needed):
        DataManager(data).download_features(source, ["train", "val"], smoke=smoke)
    missing = [p for p in needed if not p.exists()]
    if missing:
        raise SystemExit(f"Missing feature data at pinned dataset revision: {missing}")
    verify([annotation_path(data, s) for s in ("train", "val")] + needed)
    return needed


def ensure_sports_data(root: Path, source: str) -> tuple[list[Path], dict[str, str]]:
    """Validate a finalized sports dataset and return its texts and tracked paths."""
    summary = json.loads((root / 'summary.json').read_text())
    if source not in summary['sources'] or summary['sampling'] != 'every_other_source_frame':
        raise ValueError('Sports dataset does not contain the requested sampling and source')
    required = {'metadata.csv', 'splits/vocab.txt', *(f'splits/{s}.txt' for s in ('train', 'val', 'test'))}
    if not required.issubset(summary['artifacts']):
        raise ValueError('Sports dataset is missing artifact checksums')
    for relative, expected in summary['artifacts'].items():
        path = root / relative
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f'Sports dataset artifact changed: {relative}')
    metadata = pd.read_csv(root / 'metadata.csv', keep_default_na=False)
    if metadata['sentence_id'].duplicated().any():
        raise ValueError('Duplicate sentence IDs in sports metadata')
    texts = dict(zip(metadata['sentence_id'], metadata['text']))
    train_ids = []
    needed = [root / 'summary.json', root / 'extraction_metadata.json', root / 'metadata.csv',
              root / 'splits' / 'vocab.txt']
    for split in ('train', 'val'):
        path = root / 'splits' / f'{split}.txt'
        names = path.read_text().splitlines()
        if len(names) != len(set(names)) or len(names) != summary['counts'][split]:
            raise ValueError(f'Invalid sports split: {split}')
        if set(names) != set(metadata.loc[metadata['split'] == split, 'sentence_id']):
            raise ValueError(f'Sports metadata does not match the {split} split')
        feature_dir = root / folder(source) / split
        if {p.stem for p in feature_dir.glob('*.npz')} != set(names):
            raise ValueError(f'Sports features do not match the {split} split')
        if split == 'train':
            train_ids = names
        for name in names:
            status = json.loads((root / 'status' / split / f'{name}.json').read_text())
            feature = root / folder(source) / split / f'{name}.npz'
            if (status.get('status') != 'complete' or status.get('source_frames', 0) < 50
                    or len(tokenize(texts[name])) < 10 or not feature.is_file()
                    or sha256(feature) != status.get('features', {}).get(source, {}).get('sha256')):
                raise ValueError(f'Invalid sports feature or metadata: {name}')
        needed.extend([path, root / folder(source) / split])
    tokens = [tokenize(texts[name]) for name in train_ids]
    vocab = build_vocab(pd.DataFrame({'TOKENS': tokens}), sum(map(len, tokens)))
    if (root / 'splits' / 'vocab.txt').read_text().splitlines() != vocab:
        raise ValueError('Sports vocabulary differs from its training sentences')
    return needed, texts


def ensure_sports(data: dict, source: str) -> tuple[list[Path], Path, Path, dict[str, str]]:
    """Download and validate the published Sports train and validation features."""
    from asl_translate.sports_extract import download_release

    root = data["processed"] / "sports" / source
    if not root.exists():
        download_release(data["processed_hub"]["repo"], data["processed_hub"]["revision"],
                         root, (source,), ("train", "val"))
    used, texts = ensure_sports_data(root, source)
    return used, root / "splits" / "vocab.txt", root / folder(source), texts


def normalize(points: np.ndarray, source: str = "mediapipe") -> np.ndarray:
    """Center each frame on the shoulders' midpoint; scale by the sentence's shoulder width."""
    left, right = SHOULDERS[source]
    center = points[:, [left, right]].mean(axis=1, keepdims=True)
    width = np.linalg.norm(points[:, left] - points[:, right], axis=-1)
    scale = float(np.median(width[width > 0])) if (width > 0).any() else 1.0
    return (points - center) / scale


def frame_features(points: np.ndarray, detected: np.ndarray, max_frames: int,
                   source: str = "mediapipe", crops: np.ndarray | None = None) -> np.ndarray:
    """(T, P, 2) points, (T, K) detection flags and optional (T, 3, C) DINOv2 crop vectors
    -> (T', [3C +] P*2 + K) model input, T' <= max_frames.

    Shared by training and live inference so both see exactly the same preprocessing.
    """
    points, detected = points.astype(np.float32), detected.astype(np.float32)
    parts = [normalize(points, source).reshape(len(points), -1), detected]
    if crops is not None:  # first, where SHuBERTEncoder expects them
        parts.insert(0, crops.astype(np.float32).reshape(len(points), -1))
    features = np.concatenate(parts, axis=1)
    if len(features) > max_frames:  # keep the whole sentence, evenly subsampled
        features = features[np.linspace(0, len(features) - 1, max_frames).astype(int)]
    return features


def load_split(folder: Path, sentences: dict[str, str], words: dict[str, int],
               max_frames: int, max_tokens: int, source: str = "mediapipe",
               units: str = "words") -> list[tuple[np.ndarray, list[int], str]]:
    """Load feature files, normalize points, and tokenize sentence references."""
    examples = []
    for path in sorted(folder.glob("*.npz"), key=lambda p: p.name):  # same order on every OS
        if path.stem not in sentences:  # filtered out (sports thresholds)
            continue
        with np.load(path) as f:
            features = frame_features(f["points"], f["detected"], max_frames, source,
                                      f["crops"] if "crops" in f.files else None)
        reference = " ".join(tokenize(sentences[path.stem]))
        ids = [words[BOS]] + [words.get(w, words[UNK]) for w in pieces(reference, units)]
        examples.append((features, (ids[: max_tokens - 1] + [words[EOS]]), reference))
    return examples


def collate(batch, pad_id: int):
    """Pad feature and token sequences and construct a frame padding mask."""
    frames = [torch.from_numpy(f) for f, _, _ in batch]
    lengths = torch.tensor([len(f) for f in frames])
    padded = nn.utils.rnn.pad_sequence(frames, batch_first=True)
    frame_pad = torch.arange(padded.size(1))[None] >= lengths[:, None]
    tokens = nn.utils.rnn.pad_sequence([torch.tensor(t) for _, t, _ in batch],
                                       batch_first=True, padding_value=pad_id)
    return padded, frame_pad, tokens, [r for _, _, r in batch]


# ---------------------------------------------------------------- train and evaluate


def evaluate(model: Seq2Seq, loader: DataLoader, itos: list[str], words: dict[str, int],
             device: torch.device, max_tokens: int, separator: str = " ") -> dict:
    """Generate validation translations and calculate BLEU and mean confidence."""
    model.eval()
    hypotheses, references, confidences = [], [], []
    for frames, frame_pad, _, refs in loader:
        ids, logps = model.generate(frames.to(device), frame_pad.to(device), words[BOS],
                                    words[EOS], max_tokens)
        for row, row_logp in zip(ids.tolist(), logps.cpu()):
            n = row.index(words[EOS]) if words[EOS] in row else len(row)
            hypotheses.append(separator.join(itos[i] for i in row[:n]))
            # Experiment Card field 8: confidence = exp(mean log-probability of the words)
            confidences.append(float(row_logp[: n + 1].mean().exp()))
        references.extend(refs)
    bleu = sacrebleu.corpus_bleu(hypotheses, [references])
    return {"bleu": round(bleu.score, 2), "mean_confidence": round(float(np.mean(confidences)), 4),
            "examples": list(zip(references[:3], hypotheses[:3]))}


def git(*args: str) -> str:
    """Run a Git command in the repository and return its standard output."""
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, check=False,
                          text=True).stdout.strip()


def main() -> None:
    """Train the selected model and record validation results."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--approach", default="BASELINE")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=None, help="default: first seed in config")
    parser.add_argument("--device", default=None, help="override training.device: cpu, mps, cuda, or auto")
    parser.add_argument("--pose_estimator", choices=list(SHOULDERS), default="mediapipe")
    parser.add_argument("--sports-root", type=Path, help="finalized sports processed-data directory")
    parser.add_argument("--subset", choices=["sports"], default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--eval_every", type=int, default=0)
    parser.add_argument("--patience", type=int, default=0)
    parser.add_argument("--tag", default=None)
    args = parser.parse_args()
    if (args.sports_root or args.subset) and (args.smoke or args.pose_estimator == "openpose"):
        parser.error("Sports features have no smoke or OpenPose set")
    if args.sports_root and args.subset:
        parser.error("Choose either --sports-root or --subset")

    cfg = load_config(args.approach)
    seed = cfg["seeds"][0] if args.seed is None else args.seed
    args.pose_estimator = args.pose_estimator or cfg["encoder"].get("source", "mediapipe")
    units = cfg["decoder"].get("units", "words")
    set_seed(seed)
    train_cfg = {**cfg["training"], **(cfg["training"]["smoke"] if args.smoke else {})}
    train_cfg["max_tokens"] = cfg["decoder"].get("max_tokens", train_cfg["max_tokens"])
    device = get_device(args.device or train_cfg["device"])
    data, started = cfg["data"], time.time()
    commit = git("rev-parse", "HEAD")
    # the results log itself is expected to change between runs, so it doesn't count as dirty
    dirty = bool(git("status", "--porcelain", "--", ".", ":!reports/results.jsonl"))

    if args.subset == "sports":
        args.sports_root = data["processed"] / "sports" / args.pose_estimator
        ensure_sports(data, args.pose_estimator)
    if args.sports_root:
        data = {**data, "processed": args.sports_root}
        used, sentences = ensure_sports_data(args.sports_root, args.pose_estimator)
        vocab_path = args.sports_root / "splits" / "vocab.txt"
    else:
        used = ensure_data(data, args.smoke, args.pose_estimator)
        vocab_path = data["processed"] / "splits" / vocab_file(args.pose_estimator)
        sentences = {}
        for split in ("train", "val"):
            df = load_annotations(data, split)
            sentences.update(zip(df["SENTENCE_NAME"], df["SENTENCE"]))
    itos = ([PAD, BOS, EOS, UNK] + vocab_path.read_text().split() if units == "words"
            else [PAD, BOS, EOS, UNK] + [chr(b) for b in range(256)])
    words = {w: i for i, w in enumerate(itos)}
    root = data["processed"] / folder(args.pose_estimator, args.smoke)
    splits = {s: load_split(root / s, sentences, words, train_cfg["max_frames"],
                            train_cfg["max_tokens"], args.pose_estimator, units)
              for s in ("train", "val")}
    print(f"train {len(splits['train'])} / val {len(splits['val'])} sentences on {device}")

    generator = torch.Generator().manual_seed(seed)
    loaders = {s: DataLoader(splits[s], batch_size=train_cfg["batch_size"], shuffle=s == "train",
                             generator=generator, collate_fn=lambda b: collate(b, words[PAD]))
               for s in ("train", "val")}
    in_dim = splits["train"][0][0].shape[1]
    model = Seq2Seq(in_dim, len(itos), cfg["encoder"], cfg["decoder"], train_cfg["max_tokens"],
                    words[PAD]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg["lr"],
                                  weight_decay=train_cfg["weight_decay"])
    loss_fn = nn.CrossEntropyLoss(ignore_index=words[PAD],
                                  label_smoothing=train_cfg["label_smoothing"])

    epochs = args.epochs or train_cfg["epochs"]
    best = {"bleu": -1.0, "epoch": 0, "state": None, "metrics": None}
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for frames, frame_pad, tokens, _ in loaders["train"]:
            frames, frame_pad, tokens = frames.to(device), frame_pad.to(device), tokens.to(device)
            logits = model(frames, frame_pad, tokens)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), tokens[:, 1:].reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item()
        line = f"epoch {epoch}: train loss {total / len(loaders['train']):.3f}"
        if args.eval_every and (epoch % args.eval_every == 0 or epoch == epochs):
            scored = evaluate(model, loaders["val"], itos, words, device, train_cfg["max_tokens"], SEPARATOR[units])
            if scored["bleu"] > best["bleu"]:
                best = {"bleu": scored["bleu"], "epoch": epoch, "metrics": scored,
                        "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            line += f" | val BLEU {scored['bleu']:.2f} (best {best['bleu']:.2f} @ {best['epoch']})"
            if args.patience and epoch - best["epoch"] >= args.patience:
                print(line, flush=True)
                print(f"early stop: no better val BLEU for {args.patience} epochs", flush=True)
                break
        print(line, flush=True)
    epochs_run = epoch

    if best["state"] is not None:  # report the selected checkpoint, not the last epoch
        model.load_state_dict(best["state"])
        metrics = best["metrics"]
    else:
        metrics = evaluate(model, loaders["val"], itos, words, device, train_cfg["max_tokens"], SEPARATOR[units])
    run_dir = cfg["run_dir"] / ("smoke" if args.smoke else "full") / f"seed_{seed}"
    if args.sports_root:
        run_dir = cfg['run_dir'] / 'sports' / args.pose_estimator / f'seed_{seed}'
    elif args.pose_estimator != "mediapipe":
        run_dir = cfg["run_dir"] / args.pose_estimator / ("smoke" if args.smoke else "full") / f"seed_{seed}"
    if args.subset:
        run_dir = cfg["run_dir"] / args.subset / args.pose_estimator / f"seed_{seed}"
    if args.tag:
        run_dir = run_dir.parent.parent / args.tag / run_dir.parent.name / run_dir.name
    run_dir.mkdir(parents=True, exist_ok=True)
    # Everything live inference needs, so the demo runs without the dataset (see infer.py).
    torch.save({"state_dict": model.state_dict(), "itos": itos, "in_dim": in_dim,
                "encoder": cfg["encoder"], "decoder": cfg["decoder"],
                "max_frames": train_cfg["max_frames"], "max_tokens": train_cfg["max_tokens"],
                "source": args.pose_estimator,
                "fps": (float(pd.read_csv(args.sports_root / "metadata.csv")["fps"].median())
                        if args.sports_root else data["eda_reference_fps"]),
                "units": units,
                "features": data["features"], "approach": args.approach, "seed": seed},
               run_dir / "model.pt")

    if args.sports_root:
        hashes = {p.relative_to(args.sports_root).as_posix(): sha256(p) for p in used}
    else:
        manifest = read_manifest()['files']
        hashes = {manifest_key(p): manifest[manifest_key(p)] for p in used}
    data_keys = sorted(hashes)
    result = {
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "approach": args.approach,
        "encoder": cfg["encoder"]["name"],
        "decoder": cfg["decoder"]["name"],
        "source": args.pose_estimator,
        "dataset": "sports" if args.sports_root else "baseline",
        "subset": args.subset,
        "tag": args.tag,
        "smoke": args.smoke,
        "epochs_run": epochs_run,
        "best_epoch": best["epoch"] if best["state"] is not None else epochs_run,
        "seed": seed,
        "split": "val",
        "n_train": len(splits["train"]),
        "n_eval": len(splits["val"]),
        "bleu": metrics["bleu"],
        "mean_confidence": metrics["mean_confidence"],
        "commit": commit,
        "dirty": dirty,
        # normalize line endings: Windows checkouts use CRLF, which would change a raw-byte hash
        "config_sha256": hashlib.sha256(
            CONFIG_PATH.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "data_sha256": hashlib.sha256("".join(hashes[k] for k in data_keys).encode()).hexdigest(),
        "data": data_keys,
        "device": str(device),
        "hardware": f"{platform.platform()} {platform.processor()}",
        "torch": torch.__version__,
        "minutes": round((time.time() - started) / 60, 2),
    }
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS, "a") as f:
        f.write(json.dumps(result) + "\n")
    print(json.dumps(result, indent=2))
    for reference, hypothesis in metrics["examples"]:
        print(f"  ref: {reference}\n  hyp: {hypothesis}")
    if dirty:
        print("Warning: uncommitted changes at start; commit before logging a result you will report.")


if __name__ == "__main__":
    main()
