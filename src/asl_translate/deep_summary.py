"""Summarize Sports and Fitness validation BLEU for every DEEP setting, and save it to reports/.

    uv run python -m asl_translate.sports_summary

Sources:
  * Trained runs (full fine-tuning, LoRA, ...): result lines in reports/results.jsonl with
    "subset": "sports". Each run's setting is its run folder name under models/DEEP/.
  * Zero-shot (full-How2Sign checkpoints, no Sports training): reports/pred_sports_zeroshot_*.csv,
    scored here with the same BLEU normalization as training (lowercased, tokenized).

Writes reports/sports_runs.csv (one row per run) and reports/sports_summary.md (mean ± SD per
setting), and prints both.
"""
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import sacrebleu

REPORTS = Path("reports")
TOKEN = re.compile(r"[a-z0-9']+")


def normalize(s: str) -> str:
    return " ".join(TOKEN.findall(str(s).lower()))


def trained_runs() -> list[dict]:
    rows = []
    for line in (REPORTS / "results.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("subset") != "sports" or r.get("smoke") or r.get("overfit"):
            continue
        setting = r["run_dir"].split("/models/DEEP/")[1].rsplit("/seed_", 1)[0]
        rows.append({"setting": setting, "seed": r["seed"],
                     "method": f"LoRA r={r['lora']['r']}" if r.get("lora") else "full fine-tuning",
                     "lr": r["lr"], "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"],
                     "n_eval": r["n_eval"], "bleu": r["bleu"], "init_from": r.get("init_from"),
                     "commit": r["commit"][:8], "dirty": r["dirty"]})
    return rows


def zero_shot_runs() -> list[dict]:
    rows = []
    for f in sorted(REPORTS.glob("pred_sports_zeroshot_*.csv")):
        df = pd.read_csv(f, keep_default_na=False)
        bleu = sacrebleu.corpus_bleu([normalize(h) for h in df["hypothesis"]],
                                     [[normalize(r) for r in df["reference"]]]).score
        seed = re.search(r"seed_(\d+)", f.stem)
        rows.append({"setting": "zero_shot", "seed": int(seed[1]) if seed else None,
                     "method": "zero-shot (no Sports training)", "lr": None, "best_epoch": None,
                     "epochs_run": 0, "n_eval": len(df), "bleu": round(bleu, 2),
                     "init_from": f.name, "commit": None, "dirty": None})
    return rows


def main() -> None:
    runs = pd.DataFrame(zero_shot_runs() + trained_runs()).sort_values(["setting", "seed"])
    runs.to_csv(REPORTS / "sports_runs.csv", index=False)

    lines = ["# Sports and Fitness validation BLEU (DEEP)", "",
             "| Setting | Method | BLEU (mean ± SD) | Seeds | n eval |",
             "|---|---|---|---|---|"]
    groups = defaultdict(list)
    for _, r in runs.iterrows():
        groups[(r["setting"], r["method"])].append(r)
    for (setting, method), rs in groups.items():
        b = [r["bleu"] for r in rs]
        sd = f" ± {np.std(b, ddof=1):.2f}" if len(b) > 1 else ""
        lines.append(f"| {setting} | {method} | {np.mean(b):.2f}{sd} | {len(b)} | {rs[0]['n_eval']} |")
    if runs["dirty"].fillna(False).any():
        lines += ["", "Note: some runs started with uncommitted changes (dirty = true)."]
    (REPORTS / "sports_summary.md").write_text("\n".join(lines) + "\n")

    print(runs.to_string(index=False))
    print()
    print("\n".join(lines))
    print(f"\nSaved {REPORTS / 'sports_runs.csv'} and {REPORTS / 'sports_summary.md'}")


if __name__ == "__main__":
    main()