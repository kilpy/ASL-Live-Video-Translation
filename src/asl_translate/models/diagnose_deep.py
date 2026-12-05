"""Diagnose the DEEP overfit run: are the features distinct, and does the model use them?

    uv run python -m asl_translate.models.diagnose_deep

1. Feature check: for the 10 overfit sentences, prints each feature file's shape, NaNs and
   spread, the input streams' health, and how similar different sentences' features are.
   Cosine similarities near 1.0 between *different* sentences mean the features carry little
   sentence-specific information, pointing to a problem upstream in the SHuBERT pipeline.
2. Input check: loads the overfit checkpoint and generates from real, zeroed, and shuffled
   features. If all three give the same outputs, the model ignores its input.
"""
import numpy as np
import torch
from transformers import AutoTokenizer, T5ForConditionalGeneration

from asl_translate.config import get_device, load_config
from asl_translate.models.deep import DeepSeq2Seq
from asl_translate.models.train_deep import ShubertSentences, make_collate, split_data

N = 10


def main() -> None:
    cfg = load_config("DEEP")
    data, enc, dec = cfg["data"], cfg["encoder"], cfg["decoder"]
    features_dir = data["interim"] / enc["features_dir"]
    paths, texts = split_data(data, "train", "smoke_train", features_dir)
    paths, texts = paths[:N], texts[:N]

    print("\n=== 1. Features")
    pooled = []
    for p in paths:
        x = np.load(p).astype(np.float32)                                 # (L, T, D)
        print(f"{p.stem}: shape {x.shape}, NaNs {int(np.isnan(x).sum())}, std {x.std():.3f}")
        pooled.append(x.mean(axis=1))                                     # (L, D)
    pooled = np.stack(pooled)                                             # (N, L, D)
    for layer in (0, pooled.shape[1] // 2, pooled.shape[1] - 1):
        v = pooled[:, layer] / np.linalg.norm(pooled[:, layer], axis=1, keepdims=True)
        off = (v @ v.T)[~np.eye(len(v), dtype=bool)]
        print(f"layer {layer}: cosine between different sentences mean {off.mean():.3f}, "
              f"min {off.min():.3f}, max {off.max():.3f}")

    work = features_dir / "train"
    print("\nInput streams for the first 3 sentences:")
    for p in paths[:3]:
        body = np.load(work / "body" / f"{p.stem}_pose.npy")
        parts = {"face": np.load(work / "dino_face" / f"{p.stem}_face.npy"),
                 "left hand": np.load(work / "dino_lhand" / f"{p.stem}_hand1.npy"),
                 "right hand": np.load(work / "dino_rhand" / f"{p.stem}_hand2.npy")}
        streams = ", ".join(f"{k} {v.shape} std {v.std():.3f}" for k, v in parts.items())
        print(f"{p.stem}: body {body.shape}, placeholder -9999 share {(body == -9999).mean():.2f}; "
              f"{streams}")

    print("\n=== 2. Does the trained model use its input?")
    device = get_device("auto")
    tokenizer = AutoTokenizer.from_pretrained(dec["checkpoint"])
    t5 = T5ForConditionalGeneration.from_pretrained(dec["checkpoint"])
    model = DeepSeq2Seq(t5, enc["layers"], enc["dim"], enc["dropout"], 0.0).to(device)
    checkpoint = cfg["run_dir"] / "overfit" / "seed_0" / "model.pt"
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()

    dataset = ShubertSentences(paths, texts, 300)
    layers, frame_pad, _, _ = make_collate(tokenizer, 256)([dataset[i] for i in range(N)])
    layers, frame_pad = layers.to(device), frame_pad.to(device)
    with torch.no_grad():
        fused = model.fusion(layers)[~frame_pad]
        emb = t5.get_input_embeddings().weight
        print(f"fusion output RMS {fused.pow(2).mean().sqrt():.3f} vs ByT5 byte-embedding RMS "
              f"{emb.pow(2).mean().sqrt():.3f}")

    perm = torch.randperm(N, generator=torch.Generator().manual_seed(0)).to(device)
    for name, x, pad in [("real", layers, frame_pad),
                         ("zeros", torch.zeros_like(layers), frame_pad),
                         ("shuffled", layers[perm], frame_pad[perm])]:
        ids, _ = model.generate(x, pad, 60)
        outs = [tokenizer.decode(r, skip_special_tokens=True)[:45] for r in ids.tolist()]
        print(f"{name}: {len(set(outs))} distinct outputs of {N}; e.g. {outs[:3]}")


if __name__ == "__main__":
    main()