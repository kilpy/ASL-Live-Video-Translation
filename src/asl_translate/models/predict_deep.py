"""Reload a saved DEEP checkpoint and write one validation prediction per sentence.

    uv run python -m asl_translate.models.predict_deep --run_dir models/DEEP/full_lora/seed_0
    uv run python -m asl_translate.models.predict_deep --run_dir models/DEEP/full/seed_0 --beams 1 --no_repeat 0

Writes sentence_id, reference, hypothesis, confidence: the same columns dump_predictions.py
writes for the baseline, so evaluate_predictions.py scores both identically. The model is
rebuilt from the run folder's build.json (LoRA or not); runs from before build.json existed
were fully fine-tuned, which is the default when it is missing. Decoding is beam search that
blocks repeated byte sequences; --beams 1 --no_repeat 0 reproduces the old plain greedy decoding.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from asl_translate.config import get_device, load_config
from asl_translate.models.deep import beam_translate, build_model
from asl_translate.models.train_deep import ShubertSentences, make_collate, split_data


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_dir", type=Path, required=True, help="folder holding model.pt")
    p.add_argument("--subset", choices=["general", "sports"], default="general")
    p.add_argument("--out", type=Path, default=None, help="default: reports/pred_<run>.csv")
    p.add_argument("--beams", type=int, default=4)
    p.add_argument("--no_repeat", type=int, default=10, help="blocked repeat length in bytes; 0 = off")
    p.add_argument("--device", default="auto")
    p.add_argument("--batch_size", type=int, default=16)
    a = p.parse_args()

    from transformers import AutoTokenizer

    cfg = load_config("DEEP")
    data, enc, dec = cfg["data"], cfg["encoder"], cfg["decoder"]
    t = {**cfg["training"], **dec.get("training", {})}
    device = get_device(a.device)
    build_path = a.run_dir / "build.json"
    settings = json.loads(build_path.read_text()) if build_path.exists() else {"lora": None}
    dec = {**dec, "checkpoint": settings.pop("checkpoint", dec["checkpoint"])}

    model = build_model(enc, dec, settings)
    model.load_state_dict(torch.load(a.run_dir / "model.pt", map_location="cpu"))
    model.to(device).eval()

    list_name = "sports_val" if a.subset == "sports" else "val"
    paths, sentences = split_data(data, "val", list_name, data["interim"] / enc["features_dir"])
    tokenizer = AutoTokenizer.from_pretrained(dec["checkpoint"])
    loader = DataLoader(ShubertSentences(paths, sentences, t["max_frames"]), batch_size=a.batch_size,
                        shuffle=False, collate_fn=make_collate(tokenizer, t["max_bytes"]))
    hyps, confs = [], []
    for layers, frame_pad, _, _ in loader:
        for ids, conf in beam_translate(model, layers.to(device), frame_pad.to(device),
                                        t["max_bytes"], a.beams, a.no_repeat):
            hyps.append(tokenizer.decode(ids, skip_special_tokens=True))
            confs.append(conf)

    run = "_".join(a.run_dir.parts[-2:])
    out = a.out or Path("reports") / f"pred_{run}_b{a.beams}_nr{a.no_repeat}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"sentence_id": [x.stem for x in paths], "reference": sentences,
                  "hypothesis": hyps, "confidence": confs}).to_csv(out, index=False)
    print(f"{len(hyps)} predictions from {a.run_dir / 'model.pt'} -> {out}")


if __name__ == "__main__":
    main()