"""Experiment matrix for a 16:9 slide, built from reports/research/*.jsonl."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

repo = Path(sys.argv[1])
R = [json.loads(l) for l in (repo / "reports/research/results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
Q = [json.loads(l) for l in (repo / "reports/research/retrieval.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def stats(name, source="mediapipe", seeds=None):
    rs = [r for r in R if r["name"] == name and r["source"] == source and (seeds is None or r["seed"] in seeds)]
    qs = [q for q in Q if q["name"] == name and q["source"] == source and (seeds is None or q["seed"] in seeds)]
    tests = [r["test"]["bleu"] for r in rs if r.get("test")]
    return [np.mean([r["val"]["bleu"] for r in rs]), np.mean([r["val"]["chrf"] for r in rs]),
            np.mean([r["val"]["distinct"] for r in rs]) * 100,
            np.mean(tests) if tests else np.nan,
            np.mean([q["median_rank"] for q in qs]) if qs else np.nan]


# (label, values, style) ; style: floor | key | normal
groups = [
    ("Recipe  ·  3 seeds", [
        ("Constant sentence (reference floor)", [2.12, 20.0, 0.3, 1.49, np.nan], "floor"),
        ("Original BASELINE recipe", stats("final_base"), "normal"),
        ("Improved recipe: augmentation + beam 4 + repeat blocking", stats("final"), "key"),
    ]),
    ("Added training objectives  ·  3 seeds", [
        ("+ Text → pose reconstruction", stats("aux_rec"), "normal"),
        ("+ Contrastive shared space", stats("aux_nce"), "normal"),
        ("+ Pose autoencoding", stats("aux_ae"), "normal"),
        ("+ Reconstruction + contrastive (VAE-style)", stats("aux_vae"), "normal"),
    ]),
    ("Single-run ablations  ·  seed 0", [
        ("Improved recipe (reference run)", stats("r1_base_aug", seeds=[0]), "normal"),
        ("Beam search only, no augmentation", stats("r1_base_beam", seeds=[0]), "normal"),
        ("Transformer encoder", stats("r1_tf_aug", seeds=[0]), "normal"),
        ("Multi-head latent attention encoder", stats("r1_mla_aug", seeds=[0]), "normal"),
        ("Pretrained T5-small decoder", stats("r1_t5s", seeds=[0]), "normal"),
        ("Wider model (d = 384)", stats("r3_wide", seeds=[0]), "normal"),
        ("Dropout 0.3", stats("r3_drop3", seeds=[0]), "normal"),
        ("Dropout 0.3 + label smoothing 0.2", stats("r3_drop3_ls2", seeds=[0]), "normal"),
        ("Beam width 8", stats("r3_beam8", seeds=[0]), "normal"),
        ("Learning rate 1e-3", stats("r3_lr1e3", seeds=[0]), "normal"),
        ("6× more data (all How2Sign, OpenPose)*", stats("r2_full_base_aug", "openpose", [0]), "normal"),
    ]),
]
columns = [("Val BLEU", "{:.2f}", True), ("Val chrF", "{:.1f}", True), ("Distinct outputs", "{:.0f}%", True),
           ("Test BLEU", "{:.2f}", True), ("Retrieval rank", "{:.0f}", False)]  # higher-is-better flags

# sequential blue, light -> dark (reference palette steps 100..550)
ramp = ["#eef5fd", "#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec"]  # light tints; text stays dark
INK, INK2, MUTED, GRID, SURFACE, FLOOR = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#ffffff", "#f1f0ec"

rows = [row for _, items in groups for row in items]
values = np.array([r[1] for r in rows], dtype=float)
shade = np.full(values.shape, np.nan)
for c, (_, _, higher) in enumerate(columns):
    col = np.array([v if rows[i][2] != "floor" else np.nan for i, v in enumerate(values[:, c])])
    ok = ~np.isnan(col)
    if ok.sum() > 1:
        lo, hi = np.nanmin(col), np.nanmax(col)
        t = (col - lo) / (hi - lo) if hi > lo else np.zeros_like(col)
        shade[:, c] = t if higher else 1 - t

plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
W, H = 16, 9
fig = plt.figure(figsize=(W, H), dpi=150, facecolor=SURFACE)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")

left, label_w, col_w, top = 0.6, 6.6, 1.68, 1.42
row_h, group_h = 0.288, 0.40
ax.text(left, 0.55, "What we tried", fontsize=26, fontweight="bold", color=INK, va="center")
ax.text(left, 0.93, "ASL → English from pose · How2Sign Sports · MediaPipe · deeper tint = better in its column · bold = best in its group",
        fontsize=12.5, color=INK2, va="center")
for c, (name, _, higher) in enumerate(columns):
    x = left + label_w + c * col_w + col_w / 2
    ax.text(x, top, name, fontsize=11.5, fontweight="bold", color=INK, ha="center", va="center")
    ax.text(x, top + 0.24, "higher is better" if higher else "lower is better", fontsize=8.5,
            color=MUTED, ha="center", va="center")

best = np.zeros(values.shape, dtype=bool)
start = 0
for _, items in groups:
    block = slice(start, start + len(items))
    for c, (_, _, higher) in enumerate(columns):
        col = np.array([np.nan if rows[k][2] == "floor" else values[k, c] for k in range(start, start + len(items))])
        if (~np.isnan(col)).sum() > 1:
            best[start + (np.nanargmax(col) if higher else np.nanargmin(col)), c] = True
    start += len(items)
y, i = top + 0.52, 0
for title, items in groups:
    ax.text(left, y + group_h * 0.55, title.upper(), fontsize=9.5, fontweight="bold", color=MUTED,
            va="center")
    ax.plot([left, left + label_w + len(columns) * col_w], [y + group_h * 0.95] * 2, color=GRID, lw=1)
    y += group_h
    for label, vals, style in items:
        cy = y + row_h / 2
        weight = "bold" if style == "key" else "normal"
        ax.text(left, cy, label, fontsize=11, color=INK2 if style == "floor" else INK, va="center",
                fontweight=weight, fontstyle="italic" if style == "floor" else "normal")
        for c, (_, fmt, _) in enumerate(columns):
            x0 = left + label_w + c * col_w
            v, s = values[i, c], shade[i, c]
            if style == "floor":
                fill = FLOOR
            elif np.isnan(v):
                fill = None
            else:
                fill = ramp[int(round(s * (len(ramp) - 1)))]
            if fill:
                ax.add_patch(FancyBboxPatch((x0 + 0.05, y + 0.035), col_w - 0.1, row_h - 0.07,
                                            boxstyle="round,pad=0,rounding_size=0.05", fc=fill, ec="none"))
            text = "–" if np.isnan(v) else fmt.format(v)
            dark = False
            ax.text(x0 + col_w / 2, cy, text, fontsize=11, ha="center", va="center",
                    color=MUTED if np.isnan(v) else INK,
                    fontweight="bold" if best[i, c] or style == "key" else "normal")
        if style == "key":
            ax.add_patch(FancyBboxPatch((left - 0.15, y + 0.01), label_w + len(columns) * col_w + 0.2,
                                        row_h - 0.02, boxstyle="round,pad=0,rounding_size=0.06",
                                        fc="none", ec="#1c5cab", lw=1.6))
        y += row_h
        i += 1

ax.text(left, y + 0.28, "Means over seeds. Single-run ablations chose checkpoints on BLEU alone, so gaps under ~0.5 BLEU are noise. "
        "Retrieval rank: median position of the true sentence among 315 (chance ≈ 158).\n"
        "* Trained on all 24,298 How2Sign sentences, scored on the 260 sports val sentences they cover (floor 1.97 there).",
        fontsize=9, color=MUTED, va="top", linespacing=1.5)

out = repo / "reports/research/experiment_matrix"
fig.savefig(f"{out}.png", facecolor=SURFACE)
fig.savefig(f"{out}.svg", facecolor=SURFACE)
print(f"{out}.png / .svg, {len(rows)} rows, bottom at y={y:.2f} of {H}")
