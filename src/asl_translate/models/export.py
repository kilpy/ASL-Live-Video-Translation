"""Export research runs as self-contained checkpoints in the demo branch's format.

    uv run python -m asl_translate.models.export --name ft_nce --source mediapipe
    uv run python -m asl_translate.models.export --name ft_nce --source mediapipe --seed 2

Writes models/<OUT>/<source>/model.pt (default OUT: BASELINE_PLUS), a dict with the weights and
everything `models.infer.Translator` needs: itos, in_dim, encoder/decoder config blocks, source,
fps, units and the `data.features` reduction. The demo (`asl_translate.demo`, `asl_translate.app`)
loads it with `--checkpoint`, or picks it up as the newest models/**/model.pt.

Research models are BASELINE's pose GRU encoder + Transformer decoder, so only the parameter
names change; the training-only heads (text encoder, pose reconstruction, contrastive
projections) are dropped. Without --seed the export takes the seed with the best val BLEU.
"""
import argparse
import json

import torch

from asl_translate.config import REPO_ROOT, load_config
from asl_translate.models.research import BOS, EOS, OUT, PAD, UNK, checkpoint_path

TRAINING_ONLY = ("text_encoder.", "query", "pose_decoder.", "pose_head.", "to_latent_")


def demo_state_dict(state: dict) -> dict:
    """Research parameter names -> the demo branch's Seq2Seq names."""
    out = {}
    for key, value in state.items():
        if key.startswith(TRAINING_ONLY):
            continue
        if key.startswith("encoder.gru."):          # GRUEncoder wraps PoseGRUEncoder
            out["encoder." + key[len("encoder.gru."):]] = value
        elif key.startswith("decoder."):            # nn.TransformerDecoder -> decoder.stack
            out["decoder.stack." + key[len("decoder."):]] = value
        elif key.split(".")[0] in ("embed", "position", "head"):
            out["decoder." + key] = value
        else:
            raise ValueError(f"No demo name for {key}: only GRU encoder + scratch decoder export")
    return out


def export(name: str, source: str, seed: int | None = None, out: str = "BASELINE_PLUS") -> dict:
    rows = [json.loads(line) for line in (OUT / "results.jsonl").read_text(encoding="utf-8")
            .splitlines() if line.strip()]
    rows = [r for r in rows if r["name"] == name and r["source"] == source
            and (seed is None or r["seed"] == seed)]
    if not rows:
        raise SystemExit(f"No finished run {name} / {source}" + (f" / seed {seed}" if seed else ""))
    row = max(rows, key=lambda r: r["val"]["bleu"])
    args = row["args"]
    if args["encoder"] != "gru" or args["decoder"] != "scratch":
        raise SystemExit("Only GRU-encoder + scratch-decoder runs match the demo's BASELINE model")
    data = load_config()["data"]
    full_vocab = args.get("vocab") == "openpose" or args.get("data") == "full"
    vocab = (data["processed"] / "splits" / "vocab_openpose.txt" if full_vocab
             else data["processed"] / "sports" / "splits" / "vocab.txt")
    itos = [PAD, BOS, EOS, UNK] + vocab.read_text().split()
    state = demo_state_dict(torch.load(checkpoint_path(name, source, row["seed"]), map_location="cpu"))
    mediapipe = source == "mediapipe" or args.get("layout") == "mediapipe"
    checkpoint = {
        "state_dict": state, "itos": itos, "in_dim": state["encoder.proj.0.weight"].shape[1],
        "encoder": {"name": "pose_gru", "source": "mediapipe" if mediapipe else source,
                    "hidden": args["gru_hidden"], "layers": args["enc_layers"],
                    "bidirectional": True, "dropout": args["dropout"]},
        "decoder": {"name": "transformer", "units": "words", "d_model": args["d_model"],
                    "layers": args["dec_layers"], "heads": args["heads"], "ff": args["ff"],
                    "dropout": args["dropout"]},
        "max_frames": args["max_frames"], "max_tokens": args["max_tokens"],
        "source": "mediapipe" if mediapipe else source,
        "fps": 12,  # sports features keep every other frame of the ~24 fps videos
        "units": "words", "features": data["features"],
        "approach": f"BASELINE+{name}", "seed": row["seed"],
        # not read by the demo branch's greedy Translator; recorded for reference
        "decoding": {"beam": args["beam"], "no_repeat": args["no_repeat"]},
        "scores": {"val": row["val"], "test": row["test"], "best_epoch": row["best_epoch"]},
    }
    path = REPO_ROOT / "models" / out / source / "model.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)
    print(f"{name} {source} seed {row['seed']} (val BLEU {row['val']['bleu']}) -> {path}")
    return checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="research run name")
    parser.add_argument("--source", default="mediapipe")
    parser.add_argument("--seed", type=int, default=None, help="default: best val BLEU")
    parser.add_argument("--out", default="BASELINE_PLUS", help="folder under models/")
    args = parser.parse_args()
    export(args.name, args.source, args.seed, args.out)


if __name__ == "__main__":
    main()
