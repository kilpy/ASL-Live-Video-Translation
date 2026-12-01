"""Train and evaluate the DEEP approach (SHuBERT features + fusion layer + ByT5); log the result.

    uv run python -m asl_translate.models.train_deep --smoke

SHuBERT features are produced offline by run_shubert_pipeline.py and read from
interim/shubert_work/<split>/shubert/<SENTENCE_NAME>.npy as (layers, frames, 768).
--smoke uses the smoke sentence lists; otherwise the full train and val lists. Sentences
without features are skipped and counted. The test split is never read here.

BLEU is computed on the same lowercased, tokenized text as the baseline, so the two
approaches are scored identically; ByT5 itself is trained on the original sentences.
"""
import argparse
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import sacrebleu
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from asl_translate.config import CONFIG_PATH, get_device, load_config, set_seed
from asl_translate.data import load_annotations, tokenize
from asl_translate.features import read_split
from asl_translate.models.deep import DeepSeq2Seq
from asl_translate.models.train import RESULTS, git


class ShubertSentences(Dataset):
    """Loads one sentence's cached SHuBERT layers on demand (the full set does not fit in RAM)."""

    def __init__(self, paths: list[Path], sentences: list[str], max_frames: int):
        self.paths, self.sentences, self.max_frames = paths, sentences, max_frames

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> tuple[np.ndarray, str]:
        layers = np.load(self.paths[i]).astype(np.float32)           # (L, T, D)
        if layers.shape[1] > self.max_frames:                         # keep the whole sentence
            keep = np.linspace(0, layers.shape[1] - 1, self.max_frames).astype(int)
            layers = layers[:, keep]
        return layers, self.sentences[i]


def make_collate(tokenizer, max_bytes: int):
    def collate(batch):
        """Pad layers to (B, L, T, D) with a (B, T) padding mask; tokenize targets to bytes."""
        lengths = torch.tensor([x.shape[1] for x, _ in batch])
        n_layers, dim = batch[0][0].shape[0], batch[0][0].shape[2]
        layers = torch.zeros(len(batch), n_layers, int(lengths.max()), dim)
        for i, (x, _) in enumerate(batch):
            layers[i, :, : x.shape[1]] = torch.from_numpy(x)
        frame_pad = torch.arange(layers.size(2))[None] >= lengths[:, None]
        texts = [s for _, s in batch]
        labels = tokenizer(texts, padding=True, truncation=True, max_length=max_bytes,
                           return_tensors="pt").input_ids
        labels[labels == tokenizer.pad_token_id] = -100
        return layers, frame_pad, labels, texts
    return collate


def split_data(data: dict, split: str, list_name: str, features_dir: Path):
    """Return feature paths and sentences for sentences that have SHuBERT features."""
    names = read_split(data, list_name)
    df = load_annotations(data, split).set_index("SENTENCE_NAME")
    folder = features_dir / split / "shubert"
    have = [n for n in names if (folder / f"{n}.npy").exists()]
    print(f"{list_name}: {len(have)} of {len(names)} sentences have SHuBERT features")
    if not have:
        raise SystemExit(f"No SHuBERT features in {folder}; run run_shubert_pipeline.py first")
    return [folder / f"{n}.npy" for n in have], [df.loc[n, "SENTENCE"] for n in have]


def evaluate(model: DeepSeq2Seq, loader: DataLoader, tokenizer, device: torch.device,
             max_bytes: int) -> dict:
    """Validation loss, BLEU on tokenized text, and mean confidence exp(mean log-probability)."""
    model.eval()
    hypotheses, references, confidences, losses = [], [], [], []
    eos = tokenizer.eos_token_id
    for layers, frame_pad, labels, texts in loader:
        layers, frame_pad, labels = layers.to(device), frame_pad.to(device), labels.to(device)
        with torch.no_grad():
            losses.append(model(layers, frame_pad, labels).item())
        ids, logps = model.generate(layers, frame_pad, max_bytes)
        for row, row_logp in zip(ids.tolist(), logps.cpu()):
            n = row.index(eos) if eos in row else len(row)
            hypotheses.append(" ".join(tokenize(tokenizer.decode(row[:n],
                                                                 skip_special_tokens=True))))
            confidences.append(float(row_logp[: n + 1].mean().exp()))
        references.extend(" ".join(tokenize(t)) for t in texts)
    bleu = sacrebleu.corpus_bleu(hypotheses, [references])
    return {"loss": float(np.mean(losses)), "bleu": round(bleu.score, 2),
            "mean_confidence": round(float(np.mean(confidences)), 4),
            "examples": list(zip(references[:3], hypotheses[:3]))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=None, help="default: first seed in config")
    parser.add_argument("--device", default=None, help="override: cpu, mps, cuda, or auto")
    parser.add_argument("--epochs", type=int, default=None, help="override the configured epochs")
    parser.add_argument("--decoder_dropout", type=float, default=None,
                        help="override the share of decoder input bytes hidden during training")
    parser.add_argument("--overfit", type=int, default=None,
                        help="sanity check: train and evaluate on the first N train sentences")
    args = parser.parse_args()

    from transformers import AutoTokenizer, T5ForConditionalGeneration

    cfg = load_config("DEEP")
    seed = cfg["seeds"][0] if args.seed is None else args.seed
    set_seed(seed)
    dec, enc, data = cfg["decoder"], cfg["encoder"], cfg["data"]
    train_cfg = {**cfg["training"], **dec.get("training", {}),
                 **(dec.get("smoke", {}) if args.smoke else {})}
    if args.epochs is not None:
        train_cfg["epochs"] = args.epochs
    if args.decoder_dropout is not None:
        train_cfg["decoder_dropout"] = args.decoder_dropout
    train_cfg.setdefault("decoder_dropout", 0.0)
    device = get_device(args.device or train_cfg["device"])
    started, commit = time.time(), git("rev-parse", "HEAD")
    dirty = bool(git("status", "--porcelain", "--", ".", ":!reports/results.jsonl"))

    features_dir = data["interim"] / enc["features_dir"]
    prefix = "smoke_" if args.smoke else ""
    splits = {s: split_data(data, s, f"{prefix}{s}", features_dir) for s in ("train", "val")}
    if args.overfit:  # the model should memorize these; if it cannot, something is broken
        paths, texts = splits["train"]
        splits = {s: (paths[: args.overfit], texts[: args.overfit]) for s in ("train", "val")}
        train_cfg["label_smoothing"] = 0.0  # smoothing keeps the loss well above zero
        print(f"overfit check: training and evaluating on {args.overfit} train sentences")

    tokenizer = AutoTokenizer.from_pretrained(dec["checkpoint"])
    t5 = T5ForConditionalGeneration.from_pretrained(dec["checkpoint"])
    model = DeepSeq2Seq(t5, enc["layers"], enc["dim"], enc["dropout"],
                        train_cfg["label_smoothing"], train_cfg["decoder_dropout"],
                        tokenizer.unk_token_id).to(device)
    collate = make_collate(tokenizer, train_cfg["max_bytes"])
    generator = torch.Generator().manual_seed(seed)
    loaders = {s: DataLoader(ShubertSentences(*splits[s], train_cfg["max_frames"]),
                             batch_size=train_cfg["batch_size"], shuffle=s == "train",
                             generator=generator, collate_fn=collate) for s in ("train", "val")}
    # The fusion layer starts from scratch while ByT5 is pretrained, so it learns 10x faster.
    optimizer = torch.optim.AdamW(
        [{"params": model.t5.parameters()},
         {"params": model.fusion.parameters(), "lr": train_cfg["lr"] * 10}],
        lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"])
    print(f"train {len(splits['train'][0])} / val {len(splits['val'][0])} sentences on {device}; "
          f"{dec['checkpoint']}, {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M parameters")

    run_dir = (cfg["run_dir"] / ("overfit" if args.overfit else "smoke" if args.smoke else "full")
               / f"seed_{seed}")
    run_dir.mkdir(parents=True, exist_ok=True)
    best_loss, best_epoch = float("inf"), 0
    for epoch in range(1, train_cfg["epochs"] + 1):
        model.train()
        total = 0.0
        for layers, frame_pad, labels, _ in loaders["train"]:
            loss = model(layers.to(device), frame_pad.to(device), labels.to(device))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item()
        model.eval()
        with torch.no_grad():
            val_loss = float(np.mean([model(x.to(device), m.to(device), y.to(device)).item()
                                      for x, m, y, _ in loaders["val"]]))
        print(f"epoch {epoch}: train loss {total / len(loaders['train']):.3f}, "
              f"val loss {val_loss:.3f}", flush=True)
        if val_loss < best_loss:  # model selection on validation only (Experiment Card field 5)
            best_loss, best_epoch = val_loss, epoch
            torch.save(model.state_dict(), run_dir / "model.pt")

    model.load_state_dict(torch.load(run_dir / "model.pt", map_location=device))
    metrics = evaluate(model, loaders["val"], tokenizer, device, train_cfg["max_bytes"])
    feature_files = sorted(p for s in ("train", "val") for p in splits[s][0])
    fingerprint = "".join(f"{p.name}:{p.stat().st_size}" for p in feature_files)
    result = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "approach": "DEEP",
        "source": "shubert",
        "decoder": dec["checkpoint"],
        "smoke": args.smoke,
        "overfit": args.overfit,
        "seed": seed,
        "split": "train" if args.overfit else "val",
        "n_train": len(splits["train"][0]),
        "n_eval": len(splits["val"][0]),
        "decoder_dropout": train_cfg["decoder_dropout"],
        "best_epoch": best_epoch,
        "val_loss": round(best_loss, 4),
        "bleu": metrics["bleu"],
        "mean_confidence": metrics["mean_confidence"],
        "fusion_weights": [round(w, 4) for w in model.fusion.weights.softmax(0).tolist()],
        "commit": commit,
        "dirty": dirty,
        "config_sha256": hashlib.sha256(
            CONFIG_PATH.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "features_sha256": hashlib.sha256(fingerprint.encode()).hexdigest(),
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