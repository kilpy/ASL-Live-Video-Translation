"""Word spotting: which English words can be detected from pose keypoints alone?

    uv run python -m asl_translate.models.wordspot train --seeds 0 1 2   # CPU by default
    uv run python -m asl_translate.models.wordspot report                # reports/wordspot/
    uv run python -m asl_translate.models.wordspot live                  # webcam demo

How2Sign has only sentence-level labels, so each clip is labelled with the set of content words
in its English sentence (multi-label, weak supervision). A small temporal CNN (receptive field
~33 frames, ~2.7 s at 12 fps, about one sign) scores every word on every frame, and a smooth
max over time (log-sum-exp pooling) turns that into a clip score. Because the clip score is a
max over local windows, a short clip of one isolated sign can still fire the word, which is what
the live demo relies on.

Per-word metrics on held-out clips (val picks the checkpoint; test is scored once):
  AUROC      does the clip score rank clips containing the word above clips without it
  recall@5   share of clips containing the word where it is among the 5 top-scored words
  false@5    share of clips without the word where it is still among the top 5 anyway
The "unseen signers" column uses only signers 2 and 10, who never appear in training: the
closest stand-in for a new person signing at the webcam.
"""
import argparse
import json
import re
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from asl_translate.config import REPO_ROOT, load_config, set_seed
from asl_translate.models.research import PoseDataset, collate, ensure_test, load_poses
from asl_translate.models.train import ensure_sports, normalize

OUT = REPO_ROOT / "reports" / "wordspot"
MODELS = REPO_ROOT / "models" / "wordspot"
UNSEEN_SIGNERS = {2, 10}
TOP_K = 5
STOP = set("""a about above after again all also am an and any are as at be because been before
being below between both but by can could did do does doing don't down during each few for from
further get gets getting go goes going gonna got had has have having he her here hers him his how
i i'm if in into is it it's its itself just let let's like make me more most my myself no nor not
now of off on once only or other our ours out over own really right same see she should so some
something such than that that's the their them then there there's these they this those through
to too um uh under until up us very want was way we we're well were what when where which while
who whom why will with would yeah you you'll you're your yours yourself okay ok actually kind sort
lot little bit thing things one two three gonna wanna basically pretty you've i've we'll i'll
going""".split())  # noqa: SIM905


# ---------------------------------------------------------------- labels


def words_of(sentence: str) -> list[str]:
    return re.findall(r"[a-z]+(?:'[a-z]+)?", sentence.lower())


def build_lemmas(train_sentences: list[str]) -> dict[str, str]:
    """Fold simple plurals and -ing forms onto a stem seen in training (hooks->hook, kicking->kick):
    one ASL sign usually covers all of them."""
    seen = Counter(w for s in train_sentences for w in words_of(s))
    lemma = {}
    for w in seen:
        for cut, add in (("ies", "y"), ("s", ""), ("ing", ""), ("ing", "e")):
            if w.endswith(cut) and len(w) - len(cut) >= 3 and w[: -len(cut)] + add in seen:
                lemma[w] = w[: -len(cut)] + add
                break
    return lemma


def bag(sentence: str, lemma: dict[str, str]) -> set[str]:
    return {lemma.get(w, w) for w in words_of(sentence)} - STOP


def vocabulary(train_sentences: list[str], lemma: dict[str, str], min_count: int) -> list[str]:
    counts = Counter(w for s in train_sentences for w in bag(s, lemma) if len(w) > 2)
    return sorted(w for w, c in counts.items() if c >= min_count)


# ---------------------------------------------------------------- model


class Spotter(nn.Module):
    """Per-frame word logits from a dilated temporal CNN, pooled by log-sum-exp over time."""

    def __init__(self, in_dim: int, n_words: int, d: int = 192, dropout: float = 0.2,
                 sharpness: float = 5.0):
        super().__init__()
        self.sharpness = sharpness
        self.inp = nn.Sequential(nn.Linear(in_dim, d), nn.GELU(), nn.Dropout(dropout))
        self.convs = nn.ModuleList(nn.Conv1d(d, d, 5, padding=2 * k, dilation=k)
                                   for k in (1, 2, 4, 1))
        self.norms = nn.ModuleList(nn.LayerNorm(d) for _ in self.convs)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(d, n_words)

    def frame_logits(self, frames: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        x = self.inp(frames).masked_fill(pad[..., None], 0)
        for conv, norm in zip(self.convs, self.norms):
            x = x + self.drop(F.gelu(conv(norm(x).transpose(1, 2)).transpose(1, 2)))
            x = x.masked_fill(pad[..., None], 0)
        return self.out(x)  # (B, T, V)

    def forward(self, frames: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        r = self.sharpness
        logits = self.frame_logits(frames, pad).masked_fill(pad[..., None], -1e4)
        n = (~pad).sum(1, keepdim=True).clamp(min=1).float()
        return (torch.logsumexp(r * logits, dim=1) - n.log()) / r  # (B, V)


# ---------------------------------------------------------------- metrics


def auroc(scores: np.ndarray, positive: np.ndarray) -> float:
    """Rank-based AUROC (Mann-Whitney U); NaN when a class is missing."""
    n_pos, n_neg = positive.sum(), (~positive).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(scores).rank().to_numpy()
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def per_word(scores: np.ndarray, labels: np.ndarray, vocab: list[str]) -> pd.DataFrame:
    """scores, labels: (clips, words)."""
    top = np.argsort(-scores, axis=1)[:, :TOP_K]
    in_top = np.zeros_like(labels)
    np.put_along_axis(in_top, top, True, axis=1)
    rows = []
    for j, w in enumerate(vocab):
        pos = labels[:, j]
        rows.append({"word": w, "support": int(pos.sum()), "auroc": auroc(scores[:, j], pos),
                     "recall@5": in_top[pos, j].mean() if pos.any() else np.nan,
                     "false@5": in_top[~pos, j].mean() if (~pos).any() else np.nan})
    return pd.DataFrame(rows)


def mean_auroc(scores, labels, min_support: int = 3) -> float:
    vals = [auroc(scores[:, j], labels[:, j]) for j in range(labels.shape[1])
            if labels[:, j].sum() >= min_support]
    return float(np.nanmean(vals))


# ---------------------------------------------------------------- data


def load(source: str):
    """Sports items per split (points, detected, reference), word bags and signer ids."""
    data = load_config("BASELINE")["data"]
    _, _, root, sentences = ensure_sports(data, source)
    splits = {s: load_poses(root / s, sentences, source) for s in ("train", "val")}
    splits["test"] = load_poses(ensure_test(data, source), sentences, source)
    meta = pd.read_csv(data["processed"] / "sports" / source / "metadata.csv", keep_default_na=False)
    signer = dict(zip(meta["sentence_id"], meta["signer_id"]))
    names = {}
    for s, directory in (("train", root / "train"), ("val", root / "val"),
                         ("test", ensure_test(data, source))):
        names[s] = [p.stem for p in sorted(directory.glob("*.npz"), key=lambda p: p.name)
                    if p.stem in sentences]
    signers = {s: np.array([int(signer[n]) for n in names[s]]) for s in names}
    return splits, signers


def label_matrix(items, vocab, lemma) -> np.ndarray:
    index = {w: i for i, w in enumerate(vocab)}
    y = np.zeros((len(items), len(vocab)), dtype=bool)
    for i, (_, _, ref) in enumerate(items):
        for w in bag(ref, lemma):
            if w in index:
                y[i, index[w]] = True
    return y


@torch.no_grad()
def predict(model, items, max_frames, device) -> np.ndarray:
    model.eval()
    loader = DataLoader(PoseDataset(items, max_frames, False, None), batch_size=64,
                        collate_fn=collate)
    out = []
    for frames, pad, _ in loader:
        out.append(model(frames.to(device), pad.to(device)).float().cpu().numpy())
    return np.concatenate(out)


# ---------------------------------------------------------------- train / report


def train(args) -> None:
    torch.set_num_threads(args.threads)
    splits, signers = load(args.source)
    train_refs = [r for _, _, r in splits["train"]]
    lemma = build_lemmas(train_refs)
    vocab = vocabulary(train_refs, lemma, args.min_count)
    y = {s: label_matrix(items, vocab, lemma) for s, items in splits.items()}
    print(f"{len(vocab)} words (>= {args.min_count} train clips); "
          f"clips train/val/test {[len(splits[s]) for s in ('train', 'val', 'test')]}")
    device = torch.device(args.device)
    for seed in args.seeds:
        set_seed(seed)
        rng = np.random.default_rng(seed)
        dataset = PoseDataset(splits["train"], args.max_frames, True, rng)
        targets = torch.from_numpy(y["train"]).float()
        # PoseDataset returns (features, reference); carry the row index through the reference
        indexed = [(p, d, i) for i, (p, d, _) in enumerate(splits["train"])]
        dataset.items = indexed
        loader = DataLoader(dataset, batch_size=args.batch, shuffle=True, collate_fn=collate,
                            generator=torch.Generator().manual_seed(seed))
        in_dim = dataset[0][0].shape[1]
        model = Spotter(in_dim, len(vocab), args.d_model, args.dropout).to(device)
        prior = targets.mean(0).clamp(1e-4, 1 - 1e-4)
        with torch.no_grad():  # start at the base rate so early epochs aren't spent on it
            model.out.bias.copy_(torch.log(prior / (1 - prior)))
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * len(loader))
        best, history, started = (-1.0, None, 0), [], time.time()
        for epoch in range(1, args.epochs + 1):
            model.train()
            losses = []
            for frames, pad, idx in loader:
                logits = model(frames.to(device), pad.to(device))
                loss = F.binary_cross_entropy_with_logits(logits, targets[list(idx)].to(device))
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                losses.append(loss.item())
            val = mean_auroc(predict(model, splits["val"], args.max_frames, device), y["val"])
            history.append({"epoch": epoch, "loss": float(np.mean(losses)), "val_auroc": val})
            print(f"seed {seed} ep {epoch:3d} loss {np.mean(losses):.4f} val mAUROC {val:.4f} "
                  f"[{(time.time() - started) / 60:.1f} min]", flush=True)
            if val > best[0]:
                best = (val, {k: v.detach().clone() for k, v in model.state_dict().items()}, epoch)
        model.load_state_dict(best[1])
        run = MODELS / args.source / f"seed_{seed}"
        run.mkdir(parents=True, exist_ok=True)
        torch.save({"state": best[1], "vocab": vocab, "lemma": lemma, "in_dim": in_dim,
                    "d_model": args.d_model, "dropout": args.dropout, "source": args.source,
                    "max_frames": args.max_frames, "best_epoch": best[2]}, run / "spotter.pt")
        for s in ("val", "test"):
            np.save(run / f"{s}_scores.npy", predict(model, splits[s], args.max_frames, device))
        (run / "history.json").write_text(json.dumps(history, indent=1))
        print(f"seed {seed}: best epoch {best[2]}, val mAUROC {best[0]:.4f} -> {run}")
    np.savez(MODELS / args.source / "labels.npz", vocab=np.array(vocab),
             **{f"{s}_labels": y[s] for s in ("val", "test")},
             **{f"{s}_signers": signers[s] for s in ("val", "test")},
             train_support=y["train"].sum(0))


def report(args) -> None:
    """Average scores over seeds, rank words on val, confirm on test and unseen signers."""
    base = MODELS / args.source
    lab = np.load(base / "labels.npz")
    vocab = list(lab["vocab"])
    seeds = sorted(base.glob("seed_*/test_scores.npy"))
    if not seeds:
        raise SystemExit(f"No trained seeds under {base}")
    scores = {s: np.mean([np.load(p.parent / f"{s}_scores.npy") for p in seeds], axis=0)
              for s in ("val", "test")}
    tables = {s: per_word(scores[s], lab[f"{s}_labels"], vocab) for s in ("val", "test")}
    unseen = np.concatenate([np.isin(lab[f"{s}_signers"], list(UNSEEN_SIGNERS)) for s in ("val", "test")])
    held = per_word(np.concatenate([scores["val"], scores["test"]])[unseen],
                    np.concatenate([lab["val_labels"], lab["test_labels"]])[unseen], vocab)
    df = tables["val"].set_index("word").add_prefix("val_").join(
        tables["test"].set_index("word").add_prefix("test_")).join(
        held.set_index("word")[["support", "auroc", "recall@5"]].add_prefix("unseen_"))
    df["train_support"] = lab["train_support"]
    for col in ("train_support", "val_support", "test_support", "unseen_support"):
        df[col] = df[col].fillna(0).astype(int)
    # rank on val only (test stays a check); require enough val clips for a stable estimate
    ranked = df[df.val_support >= args.min_val_support].sort_values("val_auroc", ascending=False)
    OUT.mkdir(parents=True, exist_ok=True)
    df.sort_values("val_auroc", ascending=False).to_csv(OUT / f"{args.source}_words.csv")

    def fmt(x, pct=False):
        return "–" if pd.isna(x) else (f"{100 * x:.0f}%" if pct else f"{x:.2f}")

    overall = {s: mean_auroc(scores[s], lab[f"{s}_labels"]) for s in ("val", "test")}
    lines = [f"# Word spotting from {args.source} pose keypoints (sports subset)", "",
             (f"{len(vocab)} content words, {len(seeds)} seed(s) averaged. Mean AUROC over words "
             f"with ≥3 clips: val {overall['val']:.3f}, test {overall['test']:.3f} (chance 0.5)."),
             "", ("Words ranked by **val** AUROC (≥ "
             f"{args.min_val_support} val clips); test and unseen-signer columns were not used "
             "for ranking. recall@5 = word is in the model's top 5 when it was signed; "
             "false@5 = in the top 5 when it was not."), "",
             ("| # | Word | Train clips | Val clips | Val AUROC | Val recall@5 | Val false@5 | "
             "Test clips | Test AUROC | Test recall@5 | Test false@5 | Unseen-signer clips | "
             "Unseen AUROC |"), "|" + "---|" * 13]
    for i, (w, r) in enumerate(ranked.head(args.top).iterrows(), 1):
        lines.append(f"| {i} | **{w}** | {int(r.train_support)} | {int(r.val_support)} | {fmt(r.val_auroc)} | "
                     f"{fmt(r['val_recall@5'], 1)} | {fmt(r['val_false@5'], 1)} | {int(r.test_support)} | "
                     f"{fmt(r.test_auroc)} | {fmt(r['test_recall@5'], 1)} | "
                     f"{fmt(r['test_false@5'], 1)} | {int(r.unseen_support)} | {fmt(r.unseen_auroc)} |")
    (OUT / f"{args.source}_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines).encode("ascii", "replace").decode())  # Windows console is cp1252


# ---------------------------------------------------------------- live demo

# Drawing from the demo branch (demo.py). Bones over the 49 reduced points: 7 pose points (nose,
# shoulders, elbows, wrists), then the left hand (7..27) and right hand (28..48).
HAND = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
        (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17),
        (17, 18), (18, 19), (19, 20)]
BONES = [[(1, 2), (1, 3), (3, 5), (2, 4), (4, 6)],
         [(a + 7, b + 7) for a, b in HAND], [(a + 28, b + 28) for a, b in HAND]]
PARTS = ["pose", "L hand", "R hand"]                  # order of the model's 3 detection flags
COLORS = [(255, 200, 0), (0, 255, 0), (0, 128, 255)]  # BGR
GRAY = (110, 110, 110)
INSET = 180


def draw_skeleton(image, points, detected, to_px) -> None:
    """Draw the bones of each detected part; `to_px` maps a point to integer pixels."""
    import cv2
    for bones, color, ok in zip(BONES, COLORS, detected):
        if ok:
            for a, b in bones:
                cv2.line(image, to_px(points[a]), to_px(points[b]), color, 2, cv2.LINE_AA)
                cv2.circle(image, to_px(points[b]), 3, color, -1)


def draw_status(image, detected) -> None:
    """Chips for the 3 detection flags the model receives; gray = not detected."""
    import cv2
    x = 10
    for name, color, ok in zip(PARTS, COLORS, detected):
        label = f"{name} {'ok' if ok else '--'}"
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(image, (x - 4, 8), (x + w + 4, 14 + h), (0, 0, 0), -1)
        cv2.putText(image, label, (x, 10 + h), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    color if ok else GRAY, 1, cv2.LINE_AA)
        x += w + 16


def draw_model_input(image, points, detected) -> None:
    """Inset (top left before mirroring, so top right on screen) with the normalized skeleton
    the model is given: shoulder midpoint at 0, shoulder width 1."""
    import cv2
    inset = image[:INSET, :INSET]
    inset[:] = 20
    to_px = lambda p: (int(INSET / 2 + p[0] * INSET / 5), int(INSET * 0.35 + p[1] * INSET / 5))
    draw_skeleton(inset, np.nan_to_num(points), detected, to_px)
    cv2.rectangle(inset, (0, 0), (INSET - 1, INSET - 1), GRAY, 1)


REF_WINDOW = 30  # frames (~2.5 s at 12 fps), about one sign
REFS = MODELS / "mediapipe" / "refs.npz"


def load_models() -> tuple[list[Spotter], list[str]]:
    ckpts = sorted((MODELS / "mediapipe").glob("seed_*/spotter.pt"))
    if not ckpts:
        raise SystemExit("Train first: uv run python -m asl_translate.models.wordspot train")
    models = []
    for path in ckpts:
        c = torch.load(path, map_location="cpu", weights_only=False)
        m = Spotter(c["in_dim"], len(c["vocab"]), c["d_model"], c["dropout"])
        m.load_state_dict(c["state"])
        models.append(m.eval())
    return models, c["vocab"]


def refs(args) -> None:
    """For each word, the REF_WINDOW-frame stretch of a held-out (val/test) clip containing it
    where the seed-averaged spotter scores the word highest: the form of the sign the model
    learned. Saves normalized skeletons only (no video)."""
    models, vocab = load_models()
    lemma = torch.load(min((MODELS / "mediapipe").glob("seed_*/spotter.pt")),
                       map_location="cpu", weights_only=False)["lemma"]
    splits, signers = load("mediapipe")
    items = splits["val"] + splits["test"]
    who = np.concatenate([signers["val"], signers["test"]])
    out = {}
    for word in args.words.split(","):
        j, best = vocab.index(word), None
        for i, (points, detected, ref) in enumerate(items):
            if word not in bag(ref, lemma):
                continue
            x = torch.from_numpy(np.concatenate([points.reshape(len(points), -1), detected],
                                                1).astype(np.float32))[None]
            with torch.no_grad():
                frame = torch.stack([m.frame_logits(x, torch.zeros(1, x.shape[1], dtype=torch.bool))[0]
                                     for m in models]).mean(0)
                t = int(frame[:, j].argmax())
                a = max(0, min(t - REF_WINDOW // 2, x.shape[1] - REF_WINDOW))
                xs = x[:, a:a + REF_WINDOW]
                p = torch.stack([torch.sigmoid(m(xs, torch.zeros(1, xs.shape[1], dtype=torch.bool)))[0]
                                 for m in models]).mean(0)
            rank = int((p > p[j]).sum())
            key = (rank == 0, float(p[j]))
            if best is None or key > best[0]:
                best = (key, points[a:a + REF_WINDOW], detected[a:a + REF_WINDOW], int(who[i]), ref)
        (top1, prob), pts, det, signer, sentence = best
        out[f"{word}_points"], out[f"{word}_detected"] = pts, det
        print(f"{word:10s} p={prob:.2f} top1={top1} signer {signer}: \"{sentence[:90]}\"")
    np.savez(REFS, words=np.array(args.words.split(",")), **out)
    print(f"-> {REFS}")


def draw_reference(view, word: str, points, detected, frame_index: int, size: int = 280) -> None:
    """Bottom-right panel: the reference skeleton for `word`, mirrored like the camera view."""
    import cv2
    panel = np.full((size, size, 3), 25, dtype=np.uint8)
    to_px = lambda p: (int(size / 2 + p[0] * size / 4.5), int(size * 0.3 + p[1] * size / 4.5))
    k = frame_index % len(points)
    draw_skeleton(panel, np.nan_to_num(points[k]), detected[k].astype(bool), to_px)
    panel = cv2.flip(panel, 1)
    cv2.putText(panel, f"REFERENCE: {word.upper()}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(panel, "SPACE to sign it", (8, size - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (200, 200, 200), 1, cv2.LINE_AA)
    cv2.rectangle(panel, (0, 0), (size - 1, size - 1), (0, 255, 255), 1)
    h, w = view.shape[:2]
    view[h - size - 10:h - 10, w - size - 10:w - 10] = panel


def live(args) -> None:
    """Webcam: SPACE starts/stops a clip; the top words for the clip are shown (and held for
    --hold s). With refs.npz, keys 1..9 play a word's reference skeleton and make it the target,
    so the next clip is marked HIT/MISS. With --idle, the last --window s are scored between clips."""
    import cv2
    import mediapipe as mp

    from asl_translate.features import reduce
    from asl_translate.pose import MediaPipeEstimator

    data = load_config("BASELINE")["data"]
    models, vocab = load_models()
    demo = set(args.words.split(",")) if args.words else set()
    references = {}
    if REFS.exists():
        with np.load(REFS) as f:
            references = {w: (f[f"{w}_points"], f[f"{w}_detected"]) for w in f["words"]}
            demo |= set(references)
        print("Reference keys: " + ", ".join(f"{i + 1}={w}" for i, w in enumerate(references)))
    ref_words = list(references)
    fps = 11.988  # the sports features' rate
    landmarker = MediaPipeEstimator._make_landmarker()
    cap = cv2.VideoCapture(args.camera)
    buffer, clip, recording, last, result, holistic = [], [], False, -1.0, [], None
    target, target_since, verdict, held_until = None, 0.0, None, -1.0
    t0 = time.time()

    def score(frames):
        reduced = reduce(np.stack(frames), data["features"])
        points = normalize(reduced["points"].astype(np.float32), "mediapipe")
        x = np.concatenate([points.reshape(len(points), -1), reduced["detected"]], 1)
        x = torch.from_numpy(x.astype(np.float32))[None]
        pad = torch.zeros(1, len(points), dtype=torch.bool)
        with torch.no_grad():
            p = torch.stack([torch.sigmoid(m(x, pad))[0] for m in models]).mean(0).numpy()
        order = np.argsort(-p)[:TOP_K]
        return [(vocab[i], float(p[i])) for i in order]

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = time.time() - t0
        if now - last >= 1 / fps:
            last = now
            image = mp.Image(image_format=mp.ImageFormat.SRGB,
                             data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            holistic = MediaPipeEstimator.to_array(landmarker.detect_for_video(image, int(now * 1000)))
            buffer = (buffer + [holistic])[-int(args.window * fps):]
            if recording:
                clip.append(holistic)
            elif (args.idle and now > held_until and len(buffer) >= fps
                  and int(now * 4) != int((now - 1 / fps) * 4)):
                result, verdict = score(buffer), None
        frame, detected = frame.copy(), np.zeros(3, dtype=bool)
        if holistic is not None:  # landmark overlay + model-input inset, drawn before mirroring
            reduced = reduce(holistic[None], data["features"])
            points, detected = reduced["points"][0].astype(np.float32), reduced["detected"][0]
            h, w = frame.shape[:2]
            draw_skeleton(frame, points, detected, lambda p, w=w, h=h: (int(p[0] * w), int(p[1] * h)))
            draw_model_input(frame, normalize(points[None], "mediapipe")[0], detected)
        view = cv2.flip(frame, 1)  # mirror for the signer, after landmarking
        draw_status(view, detected)
        if recording:
            status = f"REC {len(clip) / fps:3.1f}s  (SPACE to score)"
        elif ref_words:
            status = "keys " + " ".join(f"{i + 1}:{w}" for i, w in enumerate(ref_words)) + "  SPACE: sign"
        else:
            status = "SPACE = record clip"
        cv2.putText(view, status, (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 255) if recording else (255, 255, 255), 2)
        if target is not None:
            draw_reference(view, target, *references[target], int((now - target_since) * fps))
        if verdict:
            text, color = verdict
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
            y = view.shape[0] - 20
            cv2.rectangle(view, (6, y - th - 10), (16 + tw, y + 8), (0, 0, 0), -1)
            cv2.putText(view, text, (11, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA)
        for i, (word, p) in enumerate(result):
            top, color = 72 + 34 * i, (0, 255, 0) if word in demo else (220, 220, 220)
            cv2.rectangle(view, (10, top), (260, top + 26), (40, 40, 40), -1)
            cv2.rectangle(view, (10, top), (10 + int(250 * p), top + 26), color, -1)
            cv2.putText(view, f"{word} {p:.2f}", (14, top + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2)
            cv2.putText(view, f"{word} {p:.2f}", (14, top + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 0, 0), 1)
        cv2.imshow("word spotting", view)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if ord("1") <= key <= ord("9") and key - ord("1") < len(ref_words):
            target, target_since = ref_words[key - ord("1")], now
            result, verdict = [], None
        if key == ord(" "):
            if recording and len(clip) >= fps / 2:
                result, held_until = score(clip), now + args.hold
                words = [w for w, _ in result]
                if target is not None:
                    verdict = ((f"{target.upper()}: HIT (#{words.index(target) + 1})", (0, 255, 0))
                               if target in words else (f"{target.upper()}: MISS", (0, 0, 255)))
                print(f"[{len(clip) / fps:.1f}s] target={target} " + ", ".join(
                    f"{w} {p:.2f}" for w, p in result) + (f"  -> {verdict[0]}" if verdict else ""))
            elif not recording:
                result, verdict = [], None
            recording, clip = not recording, []
    cap.release()
    cv2.destroyAllWindows()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--source", default="mediapipe")
    t.add_argument("--seeds", type=int, nargs="+", default=[0])
    t.add_argument("--device", default="cpu", help="cpu by default so it can run beside a GPU job")
    t.add_argument("--threads", type=int, default=8)
    t.add_argument("--min_count", type=int, default=15, help="min train clips per word")
    t.add_argument("--d_model", type=int, default=192)
    t.add_argument("--dropout", type=float, default=0.2)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--wd", type=float, default=0.01)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--max_frames", type=int, default=300)
    r = sub.add_parser("report")
    r.add_argument("--source", default="mediapipe")
    r.add_argument("--min_val_support", type=int, default=5)
    r.add_argument("--top", type=int, default=30)
    lv = sub.add_parser("live")
    lv.add_argument("--camera", type=int, default=0)
    lv.add_argument("--window", type=float, default=3.0, help="seconds scored while idle")
    lv.add_argument("--words", default="", help="comma-separated demo words to highlight")
    lv.add_argument("--idle", action="store_true", help="score the last --window s between clips")
    lv.add_argument("--hold", type=float, default=5.0, help="seconds a clip's result stays up")
    rf = sub.add_parser("refs")
    rf.add_argument("--words", default="body,help,technique,breath")
    args = p.parse_args()
    {"train": train, "report": report, "live": live, "refs": refs}[args.cmd](args)


if __name__ == "__main__":
    main()
