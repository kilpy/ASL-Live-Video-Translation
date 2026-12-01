"""Overnight sweep: BASELINE on every sports_* subset (one per pose estimator) x every seed.

    uv run python -m asl_translate.models.sweep

Each run validates every --eval_every epochs, keeps the best-BLEU weights and stops early after
--patience epochs without improvement. Finished runs (a result line with this tag) are skipped,
so the command can simply be restarted. A failed run is retried once, then the sweep moves on.
reports/<tag>.md is rewritten after every run, so partial results are always readable.
"""
import argparse
import ctypes
import json
import subprocess
import sys
import time
from datetime import datetime

import numpy as np

from asl_translate.config import REPO_ROOT, load_config

RESULTS = REPO_ROOT / "reports" / "results.jsonl"
SOURCES = ("mediapipe", "vitpose", "rtmw", "dwpose")


def keep_awake(on: bool) -> None:
    """Stop Windows from sleeping while this process runs (no settings are changed)."""
    if sys.platform == "win32":
        es_continuous, es_system_required = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(
            es_continuous | (es_system_required if on else 0))


def results(tag: str) -> list[dict]:
    """Result lines written by this sweep."""
    if not RESULTS.exists():
        return []
    rows = [json.loads(line) for line in RESULTS.read_text().splitlines() if line.strip()]
    return [r for r in rows if r.get("tag") == tag and r.get("subset") == "sports"]


def summarize(tag: str, settings: str) -> str:
    """Markdown table: mean and spread of val BLEU per estimator, plus every run."""
    rows = results(tag)
    lines = [f"# BASELINE on the sports subsets ({tag})", "",
             f"Updated {datetime.now():%Y-%m-%d %H:%M}. {settings}", "",
             ("Val BLEU of the best checkpoint (selected on val, so slightly optimistic; "
             "the test split is untouched)."), "",
             "| Estimator | Seeds done | Val BLEU mean ± sd | Best seed BLEU | Mean best epoch |",
             "|---|---|---|---|---|"]
    for source in SOURCES:
        done = [r for r in rows if r["source"] == source]
        if not done:
            lines.append(f"| {source} | 0 | | | |")
            continue
        bleu = np.array([r["bleu"] for r in done])
        lines.append(f"| {source} | {len(done)} | {bleu.mean():.2f} ± {bleu.std():.2f} | "
                     f"{bleu.max():.2f} | {np.mean([r['best_epoch'] for r in done]):.0f} |")
    lines += ["", "| Estimator | Seed | Val BLEU | Confidence | Best epoch | Epochs run | Minutes |",
              "|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (SOURCES.index(r["source"]), r["seed"])):
        lines.append(f"| {r['source']} | {r['seed']} | {r['bleu']:.2f} | "
                     f"{r['mean_confidence']:.3f} | {r['best_epoch']} | {r['epochs_run']} | "
                     f"{r['minutes']:.1f} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    """Run every estimator x seed that has no result yet."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", default="overnight")
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--eval_every", type=int, default=5)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    seeds = load_config()["seeds"]
    settings = (f"Up to {args.epochs} epochs, val BLEU every {args.eval_every}, "
                f"early stop after {args.patience} without improvement, seeds {seeds}.")
    report = REPO_ROOT / "reports" / f"{args.tag}.md"
    jobs = [(s, seed) for s in SOURCES for seed in seeds]
    keep_awake(True)
    started = time.time()
    try:
        for number, (source, seed) in enumerate(jobs, 1):
            if any(r["source"] == source and r["seed"] == seed for r in results(args.tag)):
                print(f"[{number}/{len(jobs)}] sports_{source} seed {seed}: already done", flush=True)
                continue
            for attempt in (1, 2):
                print(f"\n[{number}/{len(jobs)}] sports_{source} seed {seed} (attempt {attempt}) "
                      f"at {datetime.now():%H:%M}", flush=True)
                code = subprocess.call([
                    sys.executable, "-m", "asl_translate.models.train", "--approach", "BASELINE",
                    "--subset", "sports", "--pose_estimator", source, "--seed", str(seed),
                    "--device", args.device, "--epochs", str(args.epochs),
                    "--eval_every", str(args.eval_every), "--patience", str(args.patience),
                    "--tag", args.tag], cwd=REPO_ROOT)
                # Success = the result line was logged. On Windows, Python sometimes crashes in
                # CUDA teardown (0xC0000409) after a run has finished and saved everything.
                if any(r["source"] == source and r["seed"] == seed for r in results(args.tag)):
                    if code != 0:
                        print(f"(exit code {code} after the result was saved; run counted)",
                              flush=True)
                    break
                print(f"run failed with exit code {code} before logging a result", flush=True)
            report.write_text(summarize(args.tag, settings), encoding="utf-8", newline="\n")
    finally:
        keep_awake(False)
    report.write_text(summarize(args.tag, settings), encoding="utf-8", newline="\n")
    print(f"\nSweep finished in {(time.time() - started) / 3600:.1f} h. Summary: {report}\n")
    print(report.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
