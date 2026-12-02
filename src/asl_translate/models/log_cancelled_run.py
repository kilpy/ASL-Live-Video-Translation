"""Write the results.jsonl line a cancelled DEEP run never wrote, from its best checkpoint.

    uv run python -m asl_translate.models.log_cancelled_run --seed 0 --log logs/deep-train-12303462.out

train_deep.py saves the checkpoint with the lowest validation loss and writes its result line
only after the last epoch, so a cancelled job leaves the checkpoint but no line. This rebuilds
the line in the same format, using train_deep's own evaluate(), and reads the best epoch and
validation loss from the job's log. Extra fields mark it as cancelled.
"""
import argparse
import hashlib
import json
import platform
import re
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from asl_translate.config import CONFIG_PATH, get_device, load_config
from asl_translate.models.deep import DeepSeq2Seq
from asl_translate.models.train import RESULTS, git
from asl_translate.models.train_deep import ShubertSentences, evaluate, make_collate, split_data

EPOCH = re.compile(r"^epoch (\d+): train loss ([\d.]+), val loss ([\d.]+)")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--log", type=Path, required=True, help="the job's logs/deep-train-<id>.out")
    p.add_argument("--max_epochs", type=int, default=300, help="epochs the job was set to run")
    p.add_argument("--device", default="auto")
    a = p.parse_args()

    epochs = [(int(m[1]), float(m[3])) for line in a.log.read_text().splitlines()
              if (m := EPOCH.match(line))]
    if not epochs:
        raise SystemExit(f"No epoch lines in {a.log}")
    best_epoch, best_loss = min(epochs, key=lambda e: e[1])
    decoder_dropout = re.search(r'"decoder_dropout": ([\d.]+)', a.log.read_text())

    from transformers import AutoTokenizer, T5ForConditionalGeneration

    cfg = load_config("DEEP")
    data, enc, dec = cfg["data"], cfg["encoder"], cfg["decoder"]
    train_cfg = {**cfg["training"], **dec.get("training", {})}
    device = get_device(a.device)
    features_dir = data["interim"] / enc["features_dir"]
    splits = {s: split_data(data, s, s, features_dir) for s in ("train", "val")}

    tokenizer = AutoTokenizer.from_pretrained(dec["checkpoint"])
    model = DeepSeq2Seq(T5ForConditionalGeneration.from_pretrained(dec["checkpoint"]),
                        enc["layers"], enc["dim"], enc["dropout"], train_cfg["label_smoothing"])
    checkpoint = cfg["run_dir"] / "full" / f"seed_{a.seed}" / "model.pt"
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    model.to(device)
    loader = DataLoader(ShubertSentences(*splits["val"], train_cfg["max_frames"]),
                        batch_size=train_cfg["batch_size"], shuffle=False,
                        collate_fn=make_collate(tokenizer, train_cfg["max_bytes"]))
    metrics = evaluate(model, loader, tokenizer, device, train_cfg["max_bytes"])

    feature_files = sorted(p for s in ("train", "val") for p in splits[s][0])
    fingerprint = "".join(f"{p.name}:{p.stat().st_size}" for p in feature_files)
    result = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "approach": "DEEP",
        "source": "shubert",
        "decoder": dec["checkpoint"],
        "smoke": False,
        "overfit": None,
        "seed": a.seed,
        "split": "val",
        "n_train": len(splits["train"][0]),
        "n_eval": len(splits["val"][0]),
        "decoder_dropout": float(decoder_dropout[1]) if decoder_dropout
        else train_cfg.get("decoder_dropout", 0.0),
        "best_epoch": best_epoch,
        "val_loss": round(best_loss, 4),
        "bleu": metrics["bleu"],
        "mean_confidence": metrics["mean_confidence"],
        "fusion_weights": [round(w, 4) for w in model.fusion.weights.softmax(0).tolist()],
        "commit": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--", ".", ":!reports/results.jsonl")),
        "config_sha256": hashlib.sha256(
            CONFIG_PATH.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "features_sha256": hashlib.sha256(fingerprint.encode()).hexdigest(),
        "device": str(device),
        "hardware": f"{platform.platform()} {platform.processor()}",
        "torch": torch.__version__,
        "minutes": None,  # unknown: the job was cancelled before timing was recorded
        "cancelled": True,
        "epochs_run": max(e for e, _ in epochs),
        "max_epochs": a.max_epochs,
        "log": str(a.log),
    }
    with open(RESULTS, "a") as f:
        f.write(json.dumps(result) + "\n")
    print(json.dumps(result, indent=2))
    for reference, hypothesis in metrics["examples"]:
        print(f"  ref: {reference}\n  hyp: {hypothesis}")


if __name__ == "__main__":
    main()
