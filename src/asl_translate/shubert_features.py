"""Compute SHuBERT features with the plain-PyTorch port, in this project's environment.

Reads the DINOv2 and body inputs the preprocessing pipeline cached under
interim/shubert_work/<split>/ and writes (layers, frames, 768) features to
interim/<features_dir>/<split>/shubert/<SENTENCE_NAME>.npy, the layout train_deep reads.

    uv run python -m asl_translate.shubert_features --split val --limit 20 --compare
    uv run python -m asl_translate.shubert_features --split train
    uv run python -m asl_translate.shubert_features --split val

--compare checks each output against the fairseq features in shubert_work/<split>/shubert/
and reports the worst relative difference. Existing outputs are skipped, so reruns resume.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from asl_translate.config import get_device, load_config
from asl_translate.models.shubert import SHuBERT


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="val", help="train or val")
    p.add_argument("--state", type=Path, default=Path("models/shubert/shubert_state_dict.pt"))
    p.add_argument("--inputs", default="shubert_work", help="folder under interim with the inputs")
    p.add_argument("--out", default="shubert_torch", help="folder under interim for the outputs")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--compare", action="store_true", help="compare with the fairseq features")
    p.add_argument("--device", default="auto")
    a = p.parse_args()

    data = load_config()["data"]
    src = data["interim"] / a.inputs / a.split
    dst = data["interim"] / a.out / a.split / "shubert"
    dst.mkdir(parents=True, exist_ok=True)
    device = get_device(a.device)
    model = SHuBERT.from_checkpoint(str(a.state)).eval().to(device)
    print(f"SHuBERT port on {device}: {sum(x.numel() for x in model.parameters()) / 1e6:.1f}M "
          f"parameters, {len(model.encoder.layers)} layers")

    names = sorted(f.name.removesuffix("_face.npy") for f in (src / "dino_face").glob("*_face.npy"))
    names = names[: a.limit]
    streams = [("dino_face", "_face"), ("dino_lhand", "_hand1"), ("dino_rhand", "_hand2"),
               ("body", "_pose")]
    started, done, worst = time.time(), 0, 0.0
    for i, name in enumerate(names, 1):
        out_path = dst / f"{name}.npy"
        if out_path.exists() and not a.compare:
            continue
        paths = [src / folder / f"{name}{suffix}.npy" for folder, suffix in streams]
        if not all(x.exists() for x in paths):
            print(f"  {name}: missing an input stream, skipped")
            continue
        inputs = [torch.from_numpy(np.load(x)).float()[None].to(device) for x in paths]
        with torch.no_grad():
            layers = torch.stack(model(*inputs)["layer_results"]).squeeze(1)  # (L, T, 768)
        features = layers.cpu().numpy().astype(np.float32)
        np.save(out_path, features)
        done += 1
        if a.compare:
            ref_path = src / "shubert" / f"{name}.npy"
            if ref_path.exists():
                ref = np.load(ref_path)
                rel = np.abs(features - ref).max() / (np.abs(ref).max() + 1e-8)
                worst = max(worst, rel)
                print(f"  {name}: relative difference {rel:.2e}")
        if i % 100 == 0:
            print(f"  {i} / {len(names)} ({time.time() - started:.0f} s)", flush=True)

    print(f"\nWrote {done} feature files to {dst} in {time.time() - started:.0f} s")
    if a.compare:
        verdict = "MATCH" if worst < 1e-3 else "MISMATCH: check the port before training"
        print(f"worst relative difference vs fairseq: {worst:.2e} -> {verdict}")


if __name__ == "__main__":
    main()