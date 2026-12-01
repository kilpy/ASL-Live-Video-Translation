"""Build reports/research/final_report.md from research results. Run after research_final.sh:

    uv run python -m asl_translate.models.research_report
"""
import json
import sys

import numpy as np
import pandas as pd
import sacrebleu

from asl_translate.config import REPO_ROOT
from asl_translate.data import tokenize

OUT = REPO_ROOT / "reports" / "research"
SOURCES = ("mediapipe", "vitpose", "rtmw", "dwpose")
SPORTS = REPO_ROOT / "data" / "processed" / "sports"

ABLATIONS = [  # (run, what changed), all MediaPipe seed 0, scored on val
    ("r1_base", "Original BASELINE recipe (GRU encoder, scratch decoder, greedy)"),
    ("r1_base_beam", "+ beam 4, trigram blocking"),
    ("r1_base_aug", "+ pose augmentation (chosen recipe)"),
    ("r3_drop3", "chosen + dropout 0.3"),
    ("r3_drop3_ls2", "chosen + dropout 0.3, label smoothing 0.2"),
    ("r3_beam8", "chosen with beam 8"),
    ("r3_lr1e3", "chosen with learning rate 1e-3"),
    ("r3_wide", "chosen, wider (d_model 384)"),
    ("r1_tf_aug", "Transformer encoder (4 layers) + augmentation"),
    ("r1_mla_aug", "Multi-head latent attention encoder + augmentation"),
    ("r1_t5s", "Pretrained T5-small fed pose embeddings"),
    ("r1_t5s_aug", "Pretrained T5-small + augmentation"),
]


def load(name: str) -> list[dict]:
    path = OUT / name
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def floors() -> dict:
    """BLEU/chrF of the single training sentence that scores best on val, applied to val and test."""
    meta = pd.read_csv(SPORTS / "metadata.csv", keep_default_na=False).set_index("sentence_id")
    refs = {s: [" ".join(tokenize(meta.text[i])) for i in (SPORTS / "splits" / f"{s}.txt").read_text().split()]
            for s in ("train", "val", "test")}
    best = max(set(refs["train"]), key=lambda c: sacrebleu.corpus_bleu([c] * len(refs["val"]),
                                                                       [refs["val"]]).score)
    out = {"sentence": best}
    for s in ("val", "test"):
        hyp = [best] * len(refs[s])
        out[s] = {"bleu": sacrebleu.corpus_bleu(hyp, [refs[s]]).score,
                  "chrf": sacrebleu.corpus_chrf(hyp, [refs[s]]).score}
    return out


def mean_sd(values) -> str:
    values = np.asarray(values, dtype=float)
    return f"{values.mean():.2f} ± {values.std():.2f}" if len(values) > 1 else f"{values.mean():.2f}"


def main() -> None:
    results, retrieval = load("results.jsonl"), load("retrieval.jsonl")
    floor = floors()
    lines = ["# Improving BASELINE on the How2Sign Sports subset", "",
             ("All numbers: sentence-level ASL-to-English translation from pose keypoints, "
              "How2Sign Sports and Fitness subset (4,080 train / 315 val / 366 test sentences, ≥10 "
              "words, ≥50 source frames). Mean ± sd over 3 seeds. Recipes were chosen on val with "
              "MediaPipe seed 0; test was scored once per final model and never used for choices. "
              "Checkpoints are chosen on val greedy BLEU among those whose outputs are ≥50% "
              "distinct, because BLEU alone prefers collapsed checkpoints that emit nearly the same "
              "sentence for every clip (same rule for both recipes)."), "",
             "## Reference points", "",
             (f"- **Constant-sentence floor**: always output *“{floor['sentence']}”* "
              f"(the training sentence that scores best on val): val BLEU {floor['val']['bleu']:.2f} / "
              f"chrF {floor['val']['chrf']:.1f}; test BLEU {floor['test']['bleu']:.2f} / chrF "
              f"{floor['test']['chrf']:.1f}. A model below this has not learned to use the video."),
             "- **Retrieval chance**: top-1 = 1/315 = 0.32%, top-10 = 3.2%, median rank ≈ 158.", ""]

    def every(name):
        return [r for r in results if r["name"] == name]

    improved, original = every("final"), every("final_base")
    if improved and original:
        def test(rs):
            return np.array([r["test"]["bleu"] for r in rs if r.get("test")])

        def top(name, key):
            return np.mean([q[key] for q in retrieval if q["name"] == name] or [np.nan])
        ti, to, ft = test(improved), test(original), floor["test"]["bleu"]
        at = lines.index("## Reference points")
        lines[at:at] = [
            "## Key findings", "",
            (f"1. **The original BASELINE recipe is at the constant-sentence floor**: test BLEU "
             f"{to.mean():.2f} ± {to.std():.2f} vs a floor of {ft:.2f}; only "
             f"{(to > ft).sum()}/{len(to)} runs beat it."),
            (f"2. **Improved recipe** (same architecture + pose augmentation + beam 4 with trigram "
             f"blocking + collapse-aware checkpoint selection): test BLEU {ti.mean():.2f} ± "
             f"{ti.std():.2f} (+{(ti.mean() / to.mean() - 1) * 100:.0f}%), above the floor in "
             f"{(ti > ft).sum()}/{len(ti)} runs, and ahead on every pose estimator."),
            (f"3. **Both recipes use the video**: sentence retrieval top-1 {top('final', 'top1'):.1f}% "
             f"(improved) / {top('final_base', 'top1'):.1f}% (original) vs 0.32% chance; median "
             f"rank ≈ {top('final', 'median_rank'):.0f} of 315 vs ≈158 by chance. The BLEU gain "
             "comes from decoding and regularization; grounding is about the same."),
            ("4. **Pose estimator does not matter at this scale**: MediaPipe, ViTPose, RTMW and "
             "DWPose are within seed noise of each other."),
            ("5. **What did not help** (single runs): Transformer and multi-head latent attention "
             "encoders, a wider model, higher dropout/label smoothing, pretrained T5-small (fluent "
             "but wrong-topic output; overfits in ~5 epochs), and 6× more general How2Sign data."),
            ("6. **Translations are still not usable**: outputs are fluent sports-instruction "
             "English with occasional topic words (e.g. 'line', 'false cast' for a fishing clip). "
             "Published How2Sign results without large-scale pretraining are also in the low "
             "single digits."), ""]

    def runs(name, source):
        return [r for r in results if r["name"] == name and r["source"] == source]

    def ret(name, source):
        return [r for r in retrieval if r["name"] == name and r["source"] == source]

    lines += ["## Final comparison: original recipe vs improved recipe", "",
              ("| Estimator | Recipe | Val BLEU | Val chrF | Test BLEU | Test chrF | Distinct outputs | "
               "Retrieval top-1 % | Top-10 % | Median rank |"),
              "|---|---|---|---|---|---|---|---|---|---|"]

    def row(source, label, rs, qs):
        tests = [r["test"] for r in rs if r.get("test")]

        def cell(values):
            return mean_sd(values) if len(values) else "–"
        rank = f"{np.mean([q['median_rank'] for q in qs]):.0f}" if qs else "–"
        return (f"| {source} | {label} | {cell([r['val']['bleu'] for r in rs])} | "
                f"{cell([r['val']['chrf'] for r in rs])} | {cell([t['bleu'] for t in tests])} | "
                f"{cell([t['chrf'] for t in tests])} | "
                f"{cell([r['val']['distinct'] * 100 for r in rs])}% | {cell([q['top1'] for q in qs])} | "
                f"{cell([q['top10'] for q in qs])} | {rank} |")

    summary = {}
    for source in SOURCES:
        for name, label in (("final_base", "original"), ("final", "**improved**")):
            rs = runs(name, source)
            if rs:
                summary[(name, source)] = rs
                lines.append(row(source, label, rs, ret(name, source)))
    for name, label in (("final_base", "original"), ("final", "**improved**")):
        rs = [r for s in SOURCES for r in runs(name, s)]
        if rs:
            lines.append(row("**all 4**", label, rs, [q for s in SOURCES for q in ret(name, s)]))

    lines += ["", "## What was tried (MediaPipe, seed 0, val)", "",
              ("Single runs selected on greedy BLEU alone (before the distinct-output rule), so "
               "differences under ~0.5 BLEU are noise: re-running the chosen recipe unchanged gave "
               "1.62 instead of 2.79 purely because a collapsed checkpoint won selection."), "",
              "| Run | Change | Val BLEU | chrF | Distinct | Best epoch |", "|---|---|---|---|---|---|"]
    for name, label in ABLATIONS:
        rs = runs(name, "mediapipe")
        if rs:
            r = rs[-1]
            lines.append(f"| {name} | {label} | {r['val']['bleu']:.2f} | {r['val']['chrf']:.1f} | "
                         f"{r['val']['distinct'] * 100:.0f}% | {r['best_epoch']} |")
    full = runs("r2_full_base_aug", "openpose")
    if full:
        lines.append(f"| r2_full_base_aug | chosen recipe trained on all 24,298 How2Sign sentences "
                     f"(OpenPose), scored on the 260 sports val sentences they cover (floor 1.97) | "
                     f"{full[-1]['val']['bleu']:.2f} | {full[-1]['val']['chrf']:.1f} | "
                     f"{full[-1]['val']['distinct'] * 100:.0f}% | {full[-1]['best_epoch']} |")

    aux = [("final", "Improved recipe (no auxiliary loss)"),
           ("aux_rec", "+ text→pose reconstruction"),
           ("aux_nce", "+ clip/sentence contrastive shared space"),
           ("aux_ae", "+ pose autoencoding"),
           ("aux_vae", "+ reconstruction + contrastive (VAE-style)")]
    if any(runs(name, "mediapipe") for name, _ in aux[1:]):
        lines += ["", "## Auxiliary training objectives (MediaPipe, 3 seeds, val)", "",
                  "| Objective | Val BLEU | chrF | Distinct | Retrieval top-1 % | Top-10 % | Median rank |",
                  "|---|---|---|---|---|---|---|"]
        for name, label in aux:
            rs, qs = runs(name, "mediapipe"), ret(name, "mediapipe")
            if rs:
                rank = f"{np.mean([q['median_rank'] for q in qs]):.0f}" if qs else "–"
                lines.append(f"| {label} | {mean_sd([r['val']['bleu'] for r in rs])} | "
                             f"{mean_sd([r['val']['chrf'] for r in rs])} | "
                             f"{np.mean([r['val']['distinct'] for r in rs]) * 100:.0f}% | "
                             f"{mean_sd([q['top1'] for q in qs]) if qs else '–'} | "
                             f"{mean_sd([q['top10'] for q in qs]) if qs else '–'} | {rank} |")
        lines += ["", ("Reconstruction + contrastive gives the best BLEU, but its retrieval and output "
                       "diversity are no better, so the gain is phrasing rather than grounding. The "
                       "contrastive loss alone gives the best grounding (top-10 and median rank) "
                       "with no BLEU gain. None of these is significant at 3 seeds.")]

    best = summary.get(("final", "mediapipe"))
    if best:
        lines += ["", "## Example translations (improved recipe, MediaPipe seed 0, val)", ""]
        for ref, hyp in best[0]["examples"][:5]:
            lines += [f"- **ref:** {ref}", f"  **hyp:** {hyp}"]
    (OUT / "final_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    sys.stdout.reconfigure(encoding="utf-8")
    print((OUT / "final_report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
