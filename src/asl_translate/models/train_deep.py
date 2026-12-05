"""Train and evaluate the DEEP approach (SHuBERT features + fusion layer + ByT5); log the result.

    uv run python -m asl_translate.models.train_deep --smoke
    uv run python -m asl_translate.models.train_deep --device cuda --seed 0

Recipe (configurable under decoders.byt5.training): optional LoRA on ByT5 (only adapters and the
fusion layer train), gradient accumulation to a large effective batch, beam search that blocks
repeated byte sequences, checkpoint selection by validation BLEU every eval_every epochs, and
early stopping after `patience` epochs without a new best.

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
from asl_translate.models.deep import DeepSeq2Seq, add_lora, beam_translate, build_model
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


def read_list(data: dict, name: str) -> list[str]:
    """A split list's sentence names: checksum-verified via the manifest when it is registered
    there, otherwise read straight from processed/splits/<name>.txt (e.g. all_train)."""
    try:
        return read_split(data, name)
    except (SystemExit, KeyError, FileNotFoundError):
        path = data["processed"] / "splits" / f"{name}.txt"
        if not path.exists():
            raise SystemExit(f"No split list {path}")
        print(f"note: {name} is not in manifest.json; reading {path} directly")
        return [line for line in path.read_text().split() if line]


def split_data(data: dict, split: str, list_name: str, features_dir: Path):
    """Return feature paths and sentences for sentences that have SHuBERT features."""
    names = read_list(data, list_name)
    df = load_annotations(data, split).set_index("SENTENCE_NAME")
    folder = features_dir / split / "shubert"
    have = [n for n in names if (folder / f"{n}.npy").exists()]
    print(f"{list_name}: {len(have)} of {len(names)} sentences have SHuBERT features")
    if not have:
        raise SystemExit(f"No SHuBERT features in {folder}; run run_shubert_pipeline.py first")
    return [folder / f"{n}.npy" for n in have], [df.loc[n, "SENTENCE"] for n in have]


def evaluate(model: DeepSeq2Seq, loader: DataLoader, tokenizer, device: torch.device,
             max_bytes: int, beams: int = 4, no_repeat_ngram: int = 10,
             with_loss: bool = True) -> dict:
    """Validation loss, BLEU on tokenized text, and mean confidence, decoding with beam search."""
    model.eval()
    hypotheses, references, confidences, losses = [], [], [], []
    for layers, frame_pad, labels, texts in loader:
        layers, frame_pad = layers.to(device), frame_pad.to(device)
        if with_loss:
            with torch.no_grad():
                losses.append(model(layers, frame_pad, labels.to(device)).item())
        for ids, conf in beam_translate(model, layers, frame_pad, max_bytes, beams, no_repeat_ngram):
            text = tokenizer.decode(ids, skip_special_tokens=True)
            hypotheses.append(" ".join(tokenize(text)))
            confidences.append(conf)
        references.extend(" ".join(tokenize(t)) for t in texts)
    bleu = sacrebleu.corpus_bleu(hypotheses, [references])
    return {"loss": float(np.mean(losses)) if losses else None, "bleu": round(bleu.score, 2),
            "mean_confidence": round(float(np.mean(confidences)), 4),
            "examples": list(zip(references[:3], hypotheses[:3]))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--subset", choices=["general", "sports", "all"], default="general",
                        help="general: 1,000-word subset; sports: Sports and Fitness; "
                             "all: every How2Sign train sentence (validation stays the 1,000-word val)")
    parser.add_argument("--lr", type=float, default=None, help="override the learning rate")
    parser.add_argument("--init_from", type=Path, default=None,
                        help="start from a saved model.pt (e.g. a full-How2Sign checkpoint) instead "
                             "of the pretrained ByT5 with a fresh fusion layer")
    parser.add_argument("--features_dir", default=None,
                        help="override the features folder under interim (e.g. shubert_torch)")
    parser.add_argument("--batch_size", type=int, default=None, help="override the batch size")
    parser.add_argument("--seed", type=int, default=None, help="default: first seed in config")
    parser.add_argument("--device", default=None, help="override: cpu, mps, cuda, or auto")
    parser.add_argument("--epochs", type=int, default=None, help="override the maximum epochs")
    parser.add_argument("--decoder_dropout", type=float, default=None)
    parser.add_argument("--no_lora", action="store_true", help="fully fine-tune ByT5 instead")
    parser.add_argument("--lora_r", type=int, default=None, help="override the LoRA rank")
    parser.add_argument("--lora_targets", nargs="+", default=None,
                        help="override the ByT5 weights LoRA adapts, e.g. q k v o")
    parser.add_argument("--tag", default="", help="suffix for the run folder, e.g. lora_r4")
    parser.add_argument("--overfit", type=int, default=None,
                        help="sanity check: train and evaluate on the first N train sentences")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    cfg = load_config("DEEP")
    seed = cfg["seeds"][0] if args.seed is None else args.seed
    set_seed(seed)
    dec, enc, data = cfg["decoder"], cfg["encoder"], cfg["data"]
    t = {**cfg["training"], **dec.get("training", {}),
         **(dec.get("smoke", {}) if args.smoke else {})}
    if args.epochs is not None:
        t["epochs"] = args.epochs
    if args.decoder_dropout is not None:
        t["decoder_dropout"] = args.decoder_dropout
    if args.lr is not None:
        t["lr"] = args.lr
    if args.batch_size is not None:
        t["batch_size"] = args.batch_size
    t.setdefault("decoder_dropout", 0.0)
    accum, eval_every = t.get("grad_accum", 1), t.get("eval_every", 5)
    patience, beams, no_repeat = t.get("patience", 30), t.get("beams", 4), t.get("no_repeat_ngram", 10)
    lora = None if args.no_lora else dict(t.get("lora") or {})
    if lora:
        if args.lora_r:
            lora["r"], lora["alpha"] = args.lora_r, 2 * args.lora_r  # keep alpha / r = 2
        if args.lora_targets:
            lora["targets"] = args.lora_targets
    device = get_device(args.device or t["device"])
    started, commit = time.time(), git("rev-parse", "HEAD")
    dirty = bool(git("status", "--porcelain", "--", ".", ":!reports/results.jsonl"))

    features_dir = data["interim"] / (args.features_dir or enc["features_dir"])
    print(f"features: {features_dir}")
    prefix = "smoke_" if args.smoke else ("sports_" if args.subset == "sports" else "")
    lists = {s: f"{prefix}{s}" for s in ("train", "val")}
    if args.subset == "all" and not args.smoke:
        lists["train"] = "all_train"  # evaluation stays on the same validation list
    splits = {s: split_data(data, s, lists[s], features_dir) for s in ("train", "val")}
    if args.overfit:
        paths, texts = splits["train"]
        splits = {s: (paths[: args.overfit], texts[: args.overfit]) for s in ("train", "val")}
        t["label_smoothing"] = 0.0
        print(f"overfit check: training and evaluating on {args.overfit} train sentences")

    tokenizer = AutoTokenizer.from_pretrained(dec["checkpoint"])
    settings = {"label_smoothing": t["label_smoothing"], "decoder_dropout": t["decoder_dropout"],
                "mask_id": tokenizer.unk_token_id, "lora": lora}
    if args.init_from:
        # Load the checkpoint into a plain (non-LoRA) model first, strictly, then add LoRA on top,
        # since LoRA renames the parameters it wraps.
        model = build_model(enc, dec, {**settings, "lora": None})
        model.load_state_dict(torch.load(args.init_from, map_location="cpu"))
        print(f"initialized from {args.init_from}")
        if lora:
            add_lora(model, lora)
    else:
        model = build_model(enc, dec, settings)
    model = model.to(device)
    collate = make_collate(tokenizer, t["max_bytes"])
    generator = torch.Generator().manual_seed(seed)
    # Feature files are read from network storage, so helper processes load upcoming batches
    # while the GPU trains. Linux only: macOS starts workers differently and cannot pass
    # collate (a closure) to them, so the Mac keeps loading in the main process.
    workers = t.get("num_workers", 4) if device.type == "cuda" else 0
    loaders = {s: DataLoader(ShubertSentences(*splits[s], t["max_frames"]),
                             batch_size=t["batch_size"], shuffle=s == "train",
                             generator=generator, collate_fn=collate, num_workers=workers,
                             persistent_workers=workers > 0, pin_memory=workers > 0,
                             prefetch_factor=4 if workers else None)
               for s in ("train", "val")}

    fusion = list(model.fusion.parameters())
    fusion_ids = {id(p) for p in fusion}
    others = [p for p in model.parameters() if p.requires_grad and id(p) not in fusion_ids]
    optimizer = torch.optim.AdamW(
        [{"params": others}, {"params": fusion, "lr": t.get("fusion_lr", t["lr"] * 10)}],
        lr=t["lr"], weight_decay=t["weight_decay"])
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"train {len(splits['train'][0])} / val {len(splits['val'][0])} sentences on {device}; "
          f"{dec['checkpoint']}, {'LoRA r=' + str(lora['r']) if lora else 'full fine-tuning'}; "
          f"{n_trainable / 1e6:.2f}M of {n_total / 1e6:.0f}M parameters trainable; "
          f"effective batch {t['batch_size'] * accum}; {workers} data-loading workers")

    run_name = "overfit" if args.overfit else "smoke" if args.smoke else {
        "sports": "sports", "all": "all"}.get(args.subset, "full")
    run_dir = cfg["run_dir"] / (run_name + (f"_{args.tag}" if args.tag else "")) / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "build.json").write_text(json.dumps({"checkpoint": dec["checkpoint"], **settings}))

    best_bleu, best_epoch, best_loss, epoch = -1.0, 0, None, 0
    for epoch in range(1, t["epochs"] + 1):
        model.train()
        total, optimizer_steps = 0.0, 0
        optimizer.zero_grad()
        for i, (layers, frame_pad, labels, _) in enumerate(loaders["train"], 1):
            loss = model(layers.to(device), frame_pad.to(device), labels.to(device))
            (loss / accum).backward()
            total += loss.item()
            if i % accum == 0 or i == len(loaders["train"]):
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
                optimizer_steps += 1
        line = f"epoch {epoch}: train loss {total / len(loaders['train']):.3f}"
        if epoch % eval_every == 0 or epoch == t["epochs"]:
            m = evaluate(model, loaders["val"], tokenizer, device, t["max_bytes"], beams, no_repeat)
            line += f", val loss {m['loss']:.3f}, val BLEU {m['bleu']:.2f}"
            if m["bleu"] > best_bleu:  # model selection on validation only (Experiment Card field 5)
                best_bleu, best_epoch, best_loss = m["bleu"], epoch, m["loss"]
                torch.save(model.state_dict(), run_dir / "model.pt")
                line += "  <- best"
        print(line, flush=True)
        if epoch - best_epoch >= patience and best_epoch > 0:
            print(f"early stop: no BLEU improvement for {patience} epochs")
            break

    model.load_state_dict(torch.load(run_dir / "model.pt", map_location=device))
    metrics = evaluate(model, loaders["val"], tokenizer, device, t["max_bytes"], beams, no_repeat,
                       with_loss=False)
    feature_files = sorted(p for s in ("train", "val") for p in splits[s][0])
    fingerprint = "".join(f"{p.name}:{p.stat().st_size}" for p in feature_files)
    result = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "approach": "DEEP",
        "source": "shubert",
        "decoder": dec["checkpoint"],
        "smoke": args.smoke,
        "subset": args.subset,
        "overfit": args.overfit,
        "seed": seed,
        "split": "train" if args.overfit else "val",
        "n_train": len(splits["train"][0]),
        "n_eval": len(splits["val"][0]),
        "lora": lora,
        "init_from": str(args.init_from) if args.init_from else None,
        "effective_batch": t["batch_size"] * accum,
        "lr": t["lr"],
        "decoder_dropout": t["decoder_dropout"],
        "decoding": {"beams": beams, "no_repeat_ngram_bytes": no_repeat},
        "selection": f"val BLEU every {eval_every} epochs; patience {patience}",
        "epochs_run": epoch,
        "best_epoch": best_epoch,
        "val_loss": round(best_loss, 4) if best_loss is not None else None,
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
        "run_dir": str(run_dir),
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