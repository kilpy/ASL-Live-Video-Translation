"""Render the BASELINE architecture diagram (same content as architecture.mmd) for a 16:9 slide.

    uv run python reports/research/architecture.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
BLUE, DEEP, TINT, PANEL, LINE = "#2a78d6", "#1c5cab", "#eef5fd", "#fafaf8", "#d6d5cf"
plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]

W, H = 16, 9
fig = plt.figure(figsize=(W, H), dpi=150, facecolor="white")
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")


def panel(x, y, w, h, title, dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.18",
                                fc=PANEL if not dashed else "white", ec=LINE if not dashed else MUTED,
                                lw=1.2, ls=(0, (4, 3)) if dashed else "-"))
    ax.text(x + 0.22, y + 0.28, title.upper(), fontsize=10, fontweight="bold", color=MUTED,
            va="center")


def box(x, y, w, h, title, lines, kind="stage"):
    fc, ec, tc, sc, lw = {"stage": ("white", BLUE, INK, INK2, 1.5),
                          "model": (TINT, DEEP, INK, INK2, 2.2),
                          "result": (DEEP, DEEP, "white", "#dbe8f8", 1.5),
                          "train": ("#f6f6f3", MUTED, INK2, INK2, 1.2)}[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                fc=fc, ec=ec, lw=lw, ls=(0, (4, 3)) if kind == "train" else "-"))
    ax.text(x + w / 2, y + 0.32, title, fontsize=13, fontweight="bold", color=tc, ha="center",
            va="center")
    ax.text(x + w / 2, y + 0.58, "\n".join(lines), fontsize=10, color=sc, ha="center", va="top",
            linespacing=1.45)
    return (x, y, w, h)


def arrow(a, b, dashed=False, label=None, rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=16, lw=1.6,
                                 color=INK2 if not dashed else MUTED,
                                 ls=(0, (4, 3)) if dashed else "-",
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))
    if label:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 - 0.22, label, fontsize=9.5, color=INK2,
                ha="center", va="center",
                bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "none"})


ax.text(0.6, 0.55, "BASELINE architecture", fontsize=26, fontweight="bold", color=INK, va="center")
ax.text(0.6, 0.95, "Sentence-level ASL → English from pose keypoints · improved recipe",
        fontsize=12.5, color=INK2, va="center")

# 1 · input and pose features (top row)
panel(0.5, 1.35, 15.0, 2.35, "1 · Input and pose features")
bw, bh, by = 3.35, 1.55, 1.85
xs = [0.8, 4.5, 8.2, 11.9]
v = box(xs[0], by, bw, bh, "Signer video", ["How2Sign Sports clip", "or live webcam"])
p = box(xs[1], by, bw, bh, "Pose estimation",
        ["MediaPipe Holistic, 12 fps", "runs live; ViTPose, RTMW,", "DWPose scored the same"])
r = box(xs[2], by, bw, bh, "Keypoint reduction",
        ["7 upper-body + 2 × 21 hand points", "x / y + 3 detection flags", "= 101 values per frame"])
n = box(xs[3], by, bw, bh, "Normalization",
        ["center on shoulders, scale by", "shoulder width; fill gaps,", "cap at 300 frames"])
for a, b in [(v, p), (p, r), (r, n)]:
    arrow((a[0] + a[2], by + bh / 2), (b[0], by + bh / 2))

# 2 · model (middle row) and 3 · decoding (right)
panel(0.5, 4.05, 9.6, 2.3, "2 · BASELINE seq2seq · 5.5M parameters")
panel(10.4, 4.05, 5.1, 2.3, "3 · Decoding")
my, mh = 4.55, 1.55
e = box(0.8, my, 3.5, mh, "Pose encoder",
        ["Linear 101 → 256 + ReLU", "2-layer BiGRU,", "128 units per direction"], "model")
d = box(6.0, my, 3.8, mh, "Text decoder",
        ["3-layer Transformer, d = 256, 4 heads", "cross-attends to every frame",
         "4,809-word sports vocabulary"], "model")
b = box(10.7, my, 2.25, mh, "Beam search", ["width 4", "trigram blocking", "stops loops"])
t = box(13.15, my, 2.05, mh, "English", ["sentence", "+ confidence"], "result")
arrow((e[0] + e[2], my + mh / 2), (d[0], my + mh / 2))
ax.text((e[0] + e[2] + d[0]) / 2, my + mh / 2 - 0.42, "frame memory\nT × 256", fontsize=9.5,
        color=INK2, ha="center", va="center", linespacing=1.3)
arrow((d[0] + d[2], my + mh / 2), (b[0], my + mh / 2))
arrow((b[0] + b[2], my + mh / 2), (t[0], my + mh / 2))
# features feed the encoder: an elbow from normalization through the gap between the rows
gutter = 3.875
fx, ex = n[0] + n[2] / 2, e[0] + e[2] - 0.35  # drop right of the panel title
ax.plot([fx, fx, ex], [by + bh, gutter, gutter], color=INK2, lw=1.6, solid_joinstyle="round")
arrow((ex, gutter), (ex, my))
ax.text((fx + ex) / 2, gutter, "101 features per frame", fontsize=9.5, color=INK2, ha="center",
        va="center", bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "none"})

# training only (bottom row)
panel(0.5, 6.7, 15.0, 2.0, "Training only", dashed=True)
ty, th = 7.15, 1.35
a = box(0.8, ty, 4.6, th, "Pose augmentation",
        ["rotate ±10°, scale ±15%, shift", "speed 0.8–1.2×, drop 10% of frames"], "train")
lo = box(5.7, ty, 4.6, th, "Objective",
         ["cross-entropy, label smoothing 0.1", "AdamW 3e-4, batch 32"], "train")
s = box(10.6, ty, 4.6, th, "Checkpoint selection",
        ["val BLEU every 5 epochs, only if", "≥ 50% of outputs differ"], "train")
arrow((a[0] + a[2] / 2, ty), (e[0] + e[2] / 2, my + mh), dashed=True)
arrow((lo[0] + lo[2] / 2, ty), (d[0] + d[2] / 2, my + mh), dashed=True)
arrow((s[0] + 0.9, ty), (d[0] + d[2] * 0.82, my + mh), dashed=True)

out = Path(__file__).with_suffix("")
fig.savefig(f"{out}.png", facecolor="white")
fig.savefig(f"{out}.svg", facecolor="white")
print(f"{out}.png / .svg")
