"""Score a predictions CSV with every metric on the Experiment Card, identically for any approach.

    uv run python -m asl_translate.evaluate_predictions reports/pred_deep_seed0.csv
    uv run python -m asl_translate.evaluate_predictions predictions.csv --name baseline_seed0

Input columns: sentence_id, reference, hypothesis, confidence (from predict_deep.py or
dump_predictions.py). Decisions fixed before looking at results:

  * Correct caption: BLEURT >= --correct_cutoff (default 0.5).
  * Validation is split by source video into two fixed halves. Calibration (isotonic
    regression of correctness on confidence) and the display threshold are fit on the
    "tune" half; every confidence-based number is reported on the other ("report") half.
  * Threshold: the lowest calibrated confidence whose shown captions have a confident-error
    rate <= --target (default 0.10) on the tune half.
  * BLEU and BLEURT use lowercased, tokenized text for every approach.

Writes reports/metrics_<name>.json (summary) and reports/scored_<name>.csv (per sentence).
"""
import argparse
import hashlib
import json
import re
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import sacrebleu
import torch

TOKEN = re.compile(r"[a-z0-9']+")


def normalize(s: str) -> str:
    return " ".join(TOKEN.findall(str(s).lower())) if isinstance(s, str) else ""


def _patch_transformers_for_bleurt() -> None:
    """bleurt-pytorch imports helpers that newer Transformers versions removed.

    The pruning helpers are only used to prune attention heads, which scoring never does, so
    stand-ins that refuse to run are safe. apply_chunking_to_forward is used in the forward
    pass, so it gets a faithful reimplementation if missing.
    """
    import transformers.pytorch_utils as pu

    def unavailable(name):
        def stub(*_, **__):
            raise NotImplementedError(f"{name} was removed from Transformers; not needed for scoring")
        return stub

    for name in ("find_pruneable_heads_and_indices", "prune_linear_layer"):
        if not hasattr(pu, name):
            setattr(pu, name, unavailable(name))
    if not hasattr(pu, "apply_chunking_to_forward"):
        def apply_chunking_to_forward(forward_fn, chunk_size, chunk_dim, *inputs):
            if chunk_size <= 0:
                return forward_fn(*inputs)
            chunks = zip(*(t.chunk(t.shape[chunk_dim] // chunk_size, dim=chunk_dim) for t in inputs))
            return torch.cat([forward_fn(*c) for c in chunks], dim=chunk_dim)
        pu.apply_chunking_to_forward = apply_chunking_to_forward


def bleurt_scores(refs: list[str], hyps: list[str], checkpoint: str, device: str,
                  batch_size: int = 32) -> np.ndarray:
    _patch_transformers_for_bleurt()
    from bleurt_pytorch import BleurtForSequenceClassification, BleurtTokenizer
    tokenizer = BleurtTokenizer.from_pretrained(checkpoint)
    model = BleurtForSequenceClassification.from_pretrained(checkpoint).to(device).eval()
    scores = []
    with torch.no_grad():
        for i in range(0, len(refs), batch_size):
            batch = tokenizer(refs[i:i + batch_size], [h or "." for h in hyps[i:i + batch_size]],
                              padding="longest", truncation=True, max_length=512,
                              return_tensors="pt").to(device)
            scores.append(model(**batch).logits.flatten().cpu().numpy())
    return np.concatenate(scores)


def isotonic_fit(x: np.ndarray, y: np.ndarray):
    """Pool-adjacent-violators: a non-decreasing step function from confidence to P(correct)."""
    order = np.argsort(x)
    xs, ys = x[order], y[order].astype(float)
    blocks = [[ys[i], 1.0, xs[i], xs[i]] for i in range(len(xs))]  # mean, weight, lo, hi
    merged = []
    for b in blocks:
        merged.append(b)
        while len(merged) > 1 and merged[-2][0] > merged[-1][0]:
            m2, m1 = merged.pop(), merged.pop()
            w = m1[1] + m2[1]
            merged.append([(m1[0] * m1[1] + m2[0] * m2[1]) / w, w, m1[2], m2[3]])
    edges = np.array([b[3] for b in merged])
    values = np.array([b[0] for b in merged])
    return lambda q: values[np.minimum(np.searchsorted(edges, q, side="left"), len(values) - 1)]


def ece(conf: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in pairwise(edges):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(total)


def pick_threshold(conf: np.ndarray, correct: np.ndarray, target: float) -> float | None:
    for t in np.unique(conf):  # ascending: the first that meets the target shows the most
        shown = conf >= t
        if shown.any() and (1 - correct[shown].mean()) <= target:
            return float(t)
    return None


def group_bleu(df: pd.DataFrame) -> float:
    if df.empty:
        return float("nan")
    return round(sacrebleu.corpus_bleu(list(df["hyp_norm"]), [list(df["ref_norm"])]).score, 2)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("predictions", type=Path)
    p.add_argument("--name", default=None, help="default: the CSV's file name")
    p.add_argument("--vocab", type=Path, default=Path("data/processed/splits/vocab.txt"))
    p.add_argument("--rare_rank", type=int, default=500)
    p.add_argument("--bleurt", default="lucadiliello/BLEURT-20-D3")
    p.add_argument("--correct_cutoff", type=float, default=0.5)
    p.add_argument("--target", type=float, default=0.10)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    name = a.name or a.predictions.stem

    df = pd.read_csv(a.predictions, keep_default_na=False)
    df["ref_norm"], df["hyp_norm"] = df["reference"].map(normalize), df["hypothesis"].map(normalize)
    df["bleurt"] = bleurt_scores(list(df["ref_norm"]), list(df["hyp_norm"]), a.bleurt, a.device)
    df["correct"] = df["bleurt"] >= a.correct_cutoff
    df["video"] = df["sentence_id"].str[:11]  # How2 videos are 11-character YouTube IDs
    df["half"] = df["video"].map(lambda v: "tune" if int(hashlib.md5(v.encode()).hexdigest(), 16) % 2
                                 else "report")
    df["signer"] = df["sentence_id"].str.extract(r"-(\d+)-rgb_front")[0]
    rank = {w: i for i, w in enumerate(a.vocab.read_text().split())} if a.vocab.exists() else {}
    df["rare"] = df["ref_norm"].map(lambda r: any(rank.get(w, len(rank)) >= a.rare_rank
                                                  for w in r.split())) if rank else False

    tune, report = df[df["half"] == "tune"], df[df["half"] == "report"]
    calibrate = isotonic_fit(tune["confidence"].to_numpy(), tune["correct"].to_numpy())
    df["calibrated"] = calibrate(df["confidence"].to_numpy())
    tune, report = df[df["half"] == "tune"], df[df["half"] == "report"]
    threshold = pick_threshold(tune["calibrated"].to_numpy(), tune["correct"].to_numpy(), a.target)

    shown = (report["calibrated"] >= threshold) if threshold is not None else report["calibrated"] > 1
    summary = {
        "name": name, "n": len(df), "n_tune": len(tune), "n_report": len(report),
        "correct_cutoff": a.correct_cutoff, "target_confident_error": a.target,
        "bleu": group_bleu(df), "bleurt": round(float(df["bleurt"].mean()), 4),
        "accuracy_all_captions": round(float(df["correct"].mean()), 4),
        "threshold": threshold,
        "report_half": {
            "coverage": round(float(shown.mean()), 4),
            "confident_error_rate": round(float(1 - report.loc[shown, "correct"].mean()), 4)
            if shown.any() else None,
            "ece_raw": round(ece(report["confidence"].to_numpy(), report["correct"].to_numpy()), 4),
            "ece_calibrated": round(ece(report["calibrated"].to_numpy(),
                                        report["correct"].to_numpy()), 4),
        },
        "slices": {},
    }
    groups = {"rare_word": df[df["rare"]], "common_only": df[~df["rare"]]}
    groups |= {f"signer_{s}": g for s, g in df.groupby("signer")}
    for gname, g in groups.items():
        summary["slices"][gname] = {"n": len(g), "bleu": group_bleu(g),
                                    "bleurt": round(float(g["bleurt"].mean()), 4) if len(g) else None,
                                    "too_small": len(g) < 30}

    out_dir = Path("reports")
    out_dir.mkdir(exist_ok=True)
    (out_dir / f"metrics_{name}.json").write_text(json.dumps(summary, indent=2))
    df.drop(columns=["ref_norm", "hyp_norm"]).to_csv(out_dir / f"scored_{name}.csv", index=False)
    print(json.dumps(summary, indent=2))
    if threshold is None:
        print(f"\nNo threshold reaches a confident-error rate <= {a.target} on the tune half: "
              "per the decision rule's fallback, every caption would be withheld.")


if __name__ == "__main__":
    main()
