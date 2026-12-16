"""Regenerate the final report's results (Sections 7 and 8) from saved validation predictions.

    uv run python -m asl_translate.final_table             # tables from reports/final/*.csv
    uv run python -m asl_translate.final_table --predict   # rebuild those CSVs (needs models/ and data/)

    # BLEURT's tokenizer needs an older Transformers than DEEP training does:
    uv run --with transformers==4.46.3 --with sentencepiece --with protobuf \\
        python -m asl_translate.final_table --score

reports/final/<system>_seed_<n>.csv holds one Sports validation prediction per sentence:
sentence_id, reference, hypothesis, confidence and (after --score) bleurt. The default command
needs no weights, GPU or dataset. Definitions follow evaluate_predictions.py: a caption is correct
when BLEURT >= 0.5; calibration and the display threshold are fit on the "tune" half of the videos,
and confident-error rate, coverage and ECE are reported on the other half.

DEEP after Sports fine-tuning is included once its predictions exist as
reports/pred_sports_ft_full_seed_<n>_b4_nr10.csv (predict_deep.py --subset sports writes them).
"""
import argparse
import hashlib

import numpy as np
import pandas as pd
from sacrebleu.metrics import BLEU

from asl_translate.config import REPO_ROOT, load_config
from asl_translate.evaluate_predictions import (
    bleurt_scores,
    ece,
    isotonic_fit,
    normalize,
    pick_threshold,
)

OUT = REPO_ROOT / "reports" / "final"
SPORTS = REPO_ROOT / "data" / "processed" / "sports"
SEEDS = (0, 1, 2)
SYSTEMS = {"floor": "Constant sentence (ignores the video)",
           "baseline": "Baseline: pose GRU, Transformer decoder",
           "baseline_plus": "Baseline + augmentation, beam 4",
           "deep": "Deep: SHuBERT, ByT5 (no Sports fine-tuning)",
           "deep_ft": "Deep: SHuBERT, ByT5 (Sports fine-tuned)"}
DEEP_FILES = {"deep": ["pred_sports_zeroshot_all_full_seed_0", "pred_sports_zeroshot_all_full_seed_1",
                       "pred_sports_zeroshot_all_full40_seed_2"],
              "deep_ft": [f"pred_sports_ft_full_seed_{s}_b4_nr10" for s in SEEDS]}
# The training sentence that scores best on validation (reports/research/final_report.md).
FLOOR = ("so what you want to do is you want to make sure that you can ollie high enough to get "
         "onto whatever you're getting onto")
METRIC = BLEU()


# ---------------------------------------------------------------- predictions (needs weights, data)


def predict() -> None:
    import json

    import torch
    from torch.utils.data import DataLoader

    from asl_translate.data import load_annotations
    from asl_translate.models import research
    from asl_translate.models.infer import Translator
    from asl_translate.models.train import BOS, EOS, PAD, UNK, collate, load_split

    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config("BASELINE")
    meta = pd.read_csv(SPORTS / "metadata.csv", keep_default_na=False)
    texts = dict(zip(meta["sentence_id"], meta["text"]))
    folder = SPORTS / "landmarks" / "val"
    ids = [p.stem for p in sorted(folder.glob("*.npz"), key=lambda p: p.name)]
    assert set(ids) == set(meta[meta["split"] == "val"]["sentence_id"])
    itos = [PAD, BOS, EOS, UNK] + (SPORTS / "splits" / "vocab.txt").read_text().split()

    def save(name, hyps, conf):
        pd.DataFrame({"sentence_id": ids, "reference": [texts[i] for i in ids], "hypothesis": hyps,
                      "confidence": conf}).to_csv(OUT / f"{name}.csv", index=False)
        print(f"{name}: BLEU {bleu(pd.read_csv(OUT / f'{name}.csv', keep_default_na=False)):.2f}", flush=True)

    for seed in SEEDS:  # bare state_dicts, saved before checkpoints carried their vocabulary
        state = torch.load(REPO_ROOT / f"models/BASELINE/sports/overnight/mediapipe/seed_{seed}/model.pt",
                           map_location="cpu", weights_only=True)
        t = Translator({"state_dict": state, "itos": itos, "encoder": cfg["encoder"],
                        "in_dim": state["encoder.proj.0.weight"].shape[1], "decoder": cfg["decoder"],
                        "max_frames": cfg["training"]["max_frames"],
                        "max_tokens": cfg["training"]["max_tokens"], "source": "mediapipe", "fps": 12,
                        "features": cfg["data"]["features"]})
        # These runs were trained and logged before the encoder packed padded batches. Scoring them
        # with the packing encoder drops the mean from 2.02 to 1.26 BLEU, so use the original pass.
        enc = t.model.encoder
        enc.forward = lambda frames, frame_pad, enc=enc: enc.out(enc.gru(enc.proj(frames))[0])
        data = load_split(folder, texts, t.words, t.max_frames, t.max_tokens)
        hyps, conf = [], []
        for frames, pad, _, _ in DataLoader(data, batch_size=32,
                                            collate_fn=lambda b: collate(b, 0)):
            with torch.no_grad():
                out, logps = t.model.generate(frames.to(t.device), pad.to(t.device), t.words[BOS],
                                              t.words[EOS], t.max_tokens)
            for row, lp in zip(out.tolist(), logps.cpu()):
                n = row.index(t.words[EOS]) if t.words[EOS] in row else len(row)
                hyps.append(" ".join(itos[i] for i in row[:n]))
                conf.append(float(lp[: n + 1].mean().exp()))
        save(f"baseline_seed_{seed}", hyps, conf)

    rows = [json.loads(x) for x in (research.OUT / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    for seed in SEEDS:
        row = next(r for r in reversed(rows)
                   if (r["name"], r["source"], r["seed"]) == ("final", "mediapipe", seed))
        args = argparse.Namespace(**{"data": "sports", **row["args"]})
        splits, _ = research.load_data(args, cfg["data"], ("val",))
        dataset = research.PoseDataset(splits["val"], args.max_frames, False, None)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = research.build(args, dataset[0][0].shape[1], itos).to(device).eval()
        model.load_state_dict(torch.load(research.checkpoint_path("final", "mediapipe", seed),
                                         map_location=device))
        # Also trained before the packing change (merge 7901aa0): omit the mask, as at the time.
        model.encoder.forward = lambda frames, pad, enc=model.encoder: (enc.gru(frames), pad)
        hyps, conf, refs = [], [], []
        with torch.no_grad():
            for frames, pad, r in DataLoader(dataset, batch_size=32, collate_fn=research.collate):
                h, c = model.translate(frames.to(device), pad.to(device), args.beam, args.no_repeat)
                hyps, conf, refs = hyps + h, conf + c, refs + r
        assert [normalize(texts[i]) for i in ids] == [normalize(r) for r in refs]
        save(f"baseline_plus_seed_{seed}", hyps, conf)
    import_deep(ids)
    save("floor_seed_0", [FLOOR] * len(ids), [1.0] * len(ids))
    write_groups(ids, meta, folder, load_annotations(cfg["data"], "train")["SENTENCE"])


def import_deep(ids: list[str]) -> None:
    """DEEP runs on the cluster; its predictions arrive as committed CSVs."""
    for system, names in DEEP_FILES.items():
        for seed, name in enumerate(names):
            path = REPO_ROOT / "reports" / f"{name}.csv"
            if path.exists() and not (OUT / f"{system}_seed_{seed}.csv").exists():
                df = pd.read_csv(path, keep_default_na=False).set_index("sentence_id").loc[ids]
                df.reset_index().to_csv(OUT / f"{system}_seed_{seed}.csv", index=False)


def write_groups(ids, meta, folder, all_train) -> None:
    """Group labels, so the default command runs without the dataset."""
    train = meta[meta["split"] == "train"]
    by_id = meta.set_index("sentence_id")
    sports_words = set((SPORTS / "splits" / "vocab.txt").read_text().split())
    all_text = set(all_train.map(normalize))
    all_words = {w for t in all_text for w in t.split()}
    rows = []
    for i in ids:
        m, words = by_id.loc[i], normalize(by_id.loc[i, "text"]).split()
        with np.load(folder / f"{i}.npz") as f:
            hands = float(f["detected"][:, 1:].any(axis=1).mean())
        rows.append({"sentence_id": i, "video": i[:11], "signer": int(m["signer_id"]),
                     "signer_train_sentences": int((train["signer_id"] == m["signer_id"]).sum()),
                     "words": len(words), "unseen_sports": sum(w not in sports_words for w in words),
                     "unseen_all": sum(w not in all_words for w in words),
                     "text_in_train": " ".join(words) in all_text, "hand_frames": round(hands, 4)})
    pd.DataFrame(rows).to_csv(OUT / "groups.csv", index=False)


def score(device: str) -> None:
    for path in sorted(OUT.glob("*_seed_*.csv")):
        df = pd.read_csv(path, keep_default_na=False)
        if "bleurt" in df:  # --predict rewrites files without it
            continue
        df["bleurt"] = bleurt_scores([normalize(r) for r in df["reference"]],
                                     [normalize(h) for h in df["hypothesis"]],
                                     "lucadiliello/BLEURT-20-D3", device).round(5)
        df.to_csv(path, index=False)
        print(f"{path.stem}: BLEURT {df['bleurt'].mean():.4f}", flush=True)


# ---------------------------------------------------------------- metrics


def stats(df: pd.DataFrame) -> np.ndarray:
    """Per-sentence BLEU counts; summing rows and scoring gives corpus BLEU for any subset."""
    return np.array(METRIC._extract_corpus_statistics([normalize(h) for h in df["hypothesis"]],
                                                      [[normalize(r) for r in df["reference"]]]))


def from_stats(total: np.ndarray) -> float:
    return METRIC._compute_score_from_stats([int(x) for x in total]).score


def bleu(df: pd.DataFrame) -> float:
    return from_stats(stats(df).sum(axis=0))


def measure(df: pd.DataFrame) -> dict:
    """Every Experiment Card metric for one seed."""
    correct = (df["bleurt"] >= 0.5).to_numpy()
    tune = df["video"].map(lambda v: int(hashlib.md5(v.encode()).hexdigest(), 16) % 2 == 1).to_numpy()
    raw, unseen = df["confidence"].to_numpy(), df["unseen_sports"] > 0
    calibrated = isotonic_fit(raw[tune], correct[tune])(raw)
    threshold = pick_threshold(calibrated[tune], correct[tune], 0.10)
    shown = (calibrated >= threshold) & ~tune if threshold is not None else np.zeros(len(df), bool)
    sentence = [METRIC_SENTENCE.sentence_score(normalize(h), [normalize(r)]).score
                for h, r in zip(df["hypothesis"], df["reference"])]
    rho = pd.Series(raw).rank().corr(pd.Series(sentence).rank()) if np.ptp(raw) else np.nan  # Spearman
    return {"bleu": bleu(df), "bleu_slice": bleu(df[unseen]), "conf": raw.mean(),
            "bleurt": df["bleurt"].mean(), "bleurt_slice": df[unseen]["bleurt"].mean(),
            "correct": correct.mean() * 100, "ece": ece(raw[~tune], correct[~tune]),
            "ece_cal": ece(calibrated[~tune], correct[~tune]), "shown": int(shown.sum()),
            "wrong": int((~correct[shown]).sum()), "wrong_all": (1 - correct[~tune].mean()) * 100,
            "n_report": int((~tune).sum()), "rho": rho,
            "distinct": df["hypothesis"].nunique() / len(df) * 100}


METRIC_SENTENCE = BLEU(effective_order=True)


def intervals(runs: list[pd.DataFrame], mask: np.ndarray, draws: int = 2000) -> tuple:
    """95% intervals for seed-mean BLEU and BLEURT, resampling whole videos: sentences from one
    video share a signer, topic and set of phrases, so they are not independent."""
    rng = np.random.default_rng(0)
    codes, videos = pd.factorize(runs[0]["video"][mask])
    counts = [np.stack([np.bincount(codes, s, len(videos)) for s in stats(df)[mask].T], 1) for df in runs]
    scores = np.mean([df["bleurt"][mask].to_numpy() for df in runs], axis=0)
    sums, sizes = np.bincount(codes, scores, len(videos)), np.bincount(codes, minlength=len(videos))
    b, s = [], []
    for _ in range(draws):
        pick = rng.integers(0, len(videos), len(videos))
        b.append(np.mean([from_stats(c[pick].sum(axis=0)) for c in counts]))
        s.append(sums[pick].sum() / sizes[pick].sum())
    return (*np.percentile(b, [2.5, 97.5]), *np.percentile(s, [2.5, 97.5]))


def ms(rows: list[dict], key: str, digits: int = 2) -> str:
    v = [r[key] for r in rows]
    return f"{np.mean(v):.{digits}f}" + (f" ± {np.std(v, ddof=1):.{digits}f}" if len(v) > 1 else "")


def tables() -> str:
    groups = pd.read_csv(OUT / "groups.csv")
    runs = {s: [pd.read_csv(p, keep_default_na=False).merge(groups, on="sentence_id", validate="1:1")
                for p in sorted(OUT.glob(f"{s}_seed_*.csv"))] for s in SYSTEMS}
    unseen = groups["unseen_sports"] > 0
    lines = ["# Final results, Sports and Fitness validation", "",
             (f"n = {len(groups)} sentences from {groups['video'].nunique()} videos. Storyboard B slice: "
              f"n = {int(unseen.sum())} sentences with a word outside the Sports training vocabulary "
              f"({int((groups['unseen_all'] > 0).sum())} with a word unseen in all of How2Sign train). "
              "Mean ± sample SD over seeds."), "",
             "| System | Seeds | BLEU | BLEU, slice B | BLEURT | BLEURT, slice B | Mean conf. | Distinct % |",
             "|---|---|---|---|---|---|---|---|"]
    found = {s: [measure(df) for df in r] for s, r in runs.items() if r}
    for s, r in found.items():
        lines.append(f"| {SYSTEMS[s]} | {len(r)} | {ms(r, 'bleu')} | {ms(r, 'bleu_slice')} | {ms(r, 'bleurt', 3)} | "
                     f"{ms(r, 'bleurt_slice', 3)} | {ms(r, 'conf', 3)} | {ms(r, 'distinct', 1)} |")
    logged = pd.read_csv(REPO_ROOT / "reports" / "sports_runs.csv")
    for setting, name in (("sports_ft_full", SYSTEMS["deep_ft"]), ("sports_ft_lora16", "Deep, LoRA rank 16")):
        b = logged[logged["setting"] == setting]["bleu"]
        if setting != "sports_ft_full" or not found.get("deep_ft"):
            lines.append(f"| {name}, BLEU from the training log | {len(b)} | {b.mean():.2f} ± {b.std():.2f} | "
                         "not scored | not scored | not scored | not scored | not scored |")
    lines += ["", ("Week 7 targets: BLEURT >= 0.35 and confident-error rate <= 10%. Captions shown by the "
              f"threshold that meets 10% on the tune half, counted on the report half (n = {found['floor'][0]['n_report']}):"),
              "", "| System | Wrong / shown, by seed | Correct %, all captions | Wrong % if every caption is shown | ECE raw | ECE calibrated | Confidence vs sentence BLEU (Spearman) |",
              "|---|---|---|---|---|---|---|"]
    for s, r in found.items():
        shown = ", ".join(f"{x['wrong']}/{x['shown']}" for x in r)
        lines.append(f"| {SYSTEMS[s]} | {shown} | {ms(r, 'correct', 1)} | {ms(r, 'wrong_all', 1)} | {ms(r, 'ece', 3)} | "
                     f"{ms(r, 'ece_cal', 3)} | {ms(r, 'rho')} |")

    final = "deep_ft" if len(runs["deep_ft"]) == 3 else "deep"
    r, g = runs[final], runs[final][0]
    parts = [("All", g["words"] > 0), ("Slice B: word unseen in Sports train", g["unseen_sports"] > 0),
             ("All words seen in Sports train", g["unseen_sports"] == 0)]
    parts += [(f"Signer {s}", g["signer"] == s) for s in sorted(g["signer"].unique())]
    parts += [("Exact sentence also in train", g["text_in_train"]), ("10-20 words", g["words"] <= 20),
              ("Over 20 words", g["words"] > 20)]
    lines += ["", f"## By group: {SYSTEMS[final]}", "",
              "Mean of 3 seeds; 95% intervals from 2,000 resamples of whole videos (seed 0).", "",
              "| Group | n | Videos | BLEU | 95% CI | BLEURT | 95% CI | Mean conf. | Note |", "|---|---|---|---|---|---|---|---|---|"]
    for name, mask in parts:
        mask = mask.to_numpy()
        if not mask.any():
            continue
        lo, hi, slo, shi = intervals(r, mask)
        videos = g["video"][mask].nunique()
        note = "small: n < 30" if mask.sum() < 30 else "few videos" if videos < 5 else ""
        lines.append(f"| {name} | {mask.sum()} | {videos} | {np.mean([bleu(x[mask]) for x in r]):.2f} | "
                     f"[{lo:.2f}, {hi:.2f}] | {np.mean([x['bleurt'][mask].mean() for x in r]):.3f} | [{slo:.3f}, {shi:.3f}] | "
                     f"{np.mean([x['confidence'][mask].mean() for x in r]):.3f} | {note} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--predict", action="store_true", help="rebuild reports/final/*.csv (then run --score)")
    p.add_argument("--score", action="store_true", help="add BLEURT to files that lack it")
    p.add_argument("--device", default="cpu", help="device for --score")
    a = p.parse_args()
    if a.predict:
        predict()
        return
    if a.score:
        import_deep(pd.read_csv(OUT / "groups.csv")["sentence_id"].tolist())
        score(a.device)
    text = tables()
    (OUT / "results.md").write_text(text, encoding="utf-8", newline="\n")
    print(text.replace("±", "+/-"))


if __name__ == "__main__":
    main()
