"""Turn How2Sign's own OpenPose keypoints into the `openpose` feature source (the full dataset).

    uv run python -m asl_translate.keypoints download   # about 36 GB of JSON shards (train, val)
    uv run python -m asl_translate.keypoints convert    # stitch, re-cut at realigned times, write npz

The published keypoints are OpenPose JSON for the pre-cut clips, and those clips follow the
ORIGINAL speech-aligned timestamps. Against the realigned timestamps, 38% of train clips do not
overlap their sentence at all and only 41% overlap by half or more, so using them as published
would pair text with the wrong signing. Instead every clip is placed on its video's timeline
(clip start + frame / clip fps) and each sentence is re-cut at its REALIGNED start and end,
sampled at data.fps. A sentence is kept only if clips cover `min_coverage` of its window (the rest
fall in gaps between the original sentences). Missing frames are interpolated like every source.
"""
import argparse
import json
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

from asl_translate.config import load_config
from asl_translate.data import build_vocab, load_annotations, record
from asl_translate.pose import folder, prepare

WIDTH, HEIGHT = 1280, 720  # frontal videos; coordinates are stored as fractions like MediaPipe's
PARTS = ("pose_keypoints_2d", "hand_left_keypoints_2d", "hand_right_keypoints_2d")  # 25 + 21 + 21
SPLITS = ("train", "val")  # the test split is never extracted here


def shard_dir(data: dict, split: str) -> Path:
    """Folder of downloaded keypoint ZIP shards."""
    return data["raw"] / f"{split}_2D_keypoints" / "json"


def original_path(data: dict, split: str) -> Path:
    """Original (speech-aligned) annotations: they give each clip's start time."""
    return data["raw"] / f"how2sign_{split}.csv"


def download(data: dict, splits: list[str], workers: int = 4) -> None:
    """Fetch the keypoint shards and original CSVs at the pinned source revision."""
    from huggingface_hub import HfApi, hf_hub_download

    hub = data["source_hub"]
    for split in splits:
        hf_hub_download(hub["repo"], f"how2sign_{split}.csv", repo_type="dataset",
                        revision=hub["revision"], local_dir=data["raw"])
    files = HfApi().list_repo_files(hub["repo"], repo_type="dataset", revision=hub["revision"])
    shards = sorted(f for f in files if f.endswith(".zip")
                    and any(f.startswith(f"{s}_2D_keypoints/json/") for s in splits))
    # A few shards at a time: opening all 72 transfers at once stalled with no bytes arriving.
    def fetch(item: tuple[int, str]) -> None:
        number, shard = item
        started = time.time()
        path = hf_hub_download(hub["repo"], shard, repo_type="dataset", revision=hub["revision"],
                               local_dir=data["raw"])
        print(f"[{number}/{len(shards)}] {shard}: {Path(path).stat().st_size / 1e6:.0f} MB "
              f"in {time.time() - started:.0f}s", flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(fetch, enumerate(shards, 1)))


# ---------------------------------------------------------------- pass 1: JSON -> arrays


def parse_shard(zip_path: str, out_dir: str) -> tuple[str, int]:
    """Convert every clip in one shard to a (frames, 67, 3) float16 array: x, y, confidence."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    clips: dict[str, list[str]] = {}
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.namelist():
            if member.endswith(".json"):
                clips.setdefault(PurePosixPath(member).parent.name, []).append(member)
        for clip, members in clips.items():
            target = out / f"{clip}.npy"
            if target.exists():
                continue
            rows = []
            for member in sorted(members):  # frame numbers are zero-padded
                people = json.loads(archive.read(member))["people"]
                if not people:
                    rows.append(np.full((67, 3), np.nan, dtype=np.float32))
                    continue
                parts = [np.asarray(people[0][k], dtype=np.float32).reshape(-1, 3) for k in PARTS]
                rows.append(np.concatenate(parts))
            array = np.stack(rows)
            array[..., 0] /= WIDTH
            array[..., 1] /= HEIGHT
            np.save(target.with_suffix(".tmp.npy"), array.astype(np.float16))
            target.with_suffix(".tmp.npy").replace(target)
    return Path(zip_path).name, len(clips)


# ---------------------------------------------------------------- pass 2: stitch and re-cut


def place(clips: list[tuple[float, np.ndarray]], fps: float) -> tuple[np.ndarray, np.ndarray]:
    """Put clips on one video timeline. Returns (frames, 67, 3) with NaN gaps and a filled mask."""
    n = int(max(start * fps + len(a) for start, a in clips)) + 2
    grid = np.full((n, 67, 3), np.nan, dtype=np.float32)
    filled = np.zeros(n, dtype=bool)
    for start, clip in sorted(clips, key=lambda c: c[0]):
        index = np.arange(len(clip)) + round(start * fps)
        free = ~filled[index]  # overlapping clips show the same video: the earlier one wins
        grid[index[free]] = clip[free].astype(np.float32)
        filled[index[free]] = True
    return grid, filled


def cut(grid: np.ndarray, filled: np.ndarray, start: float, end: float, fps_in: float,
        fps_out: float) -> tuple[np.ndarray, float]:
    """Sample [start, end) at fps_out. Returns (frames, 67, 3) and the share covered by clips."""
    index = np.round(np.arange(start, end, 1 / fps_out) * fps_in).astype(int)
    if len(index) == 0:
        return np.empty((0, 67, 3), dtype=np.float32), 0.0
    inside = (index >= 0) & (index < len(grid))
    inside[inside] = filled[index[inside]]
    raw = np.full((len(index), 67, 3), np.nan, dtype=np.float32)
    raw[inside] = grid[index[inside]]
    return raw, float(inside.mean())


def stitch_video(job: tuple) -> list[tuple[str, float, bool]]:
    """Write every sentence of one video that clears the coverage bar."""
    interim, out_dir, clips, sentences, fps_in, fps_out, min_coverage = job
    loaded = [(start, np.load(Path(interim) / f"{name}.npy")) for name, start in clips
              if (Path(interim) / f"{name}.npy").exists()]
    results = []
    if not loaded:
        return [(name, 0.0, False) for name, _, _ in sentences]
    grid, filled = place(loaded, fps_in)
    for name, start, end in sentences:
        raw, coverage = cut(grid, filled, start, end, fps_in, fps_out)
        keep = len(raw) > 0 and coverage >= min_coverage
        if keep:
            path = Path(out_dir) / f"{name}.npz"
            np.savez_compressed(path, **prepare(raw))
        results.append((name, coverage, keep))
    return results


def convert(data: dict, splits: list[str], workers: int) -> None:
    """Run both passes for each split, then write the vocabulary, metadata and manifest."""
    cfg = data["keypoints"]
    processed = data["processed"] / folder("openpose")
    summary = {}
    for split in splits:
        shards = sorted(shard_dir(data, split).glob("*.zip"))
        if not shards:
            raise SystemExit(f"No shards in {shard_dir(data, split)}; run `download` first")
        interim = data["interim"] / "openpose_json" / split
        with ProcessPoolExecutor(workers) as pool:
            futures = [pool.submit(parse_shard, str(s), str(interim)) for s in shards]
            for i, future in enumerate(futures, 1):
                name, count = future.result()
                print(f"[{split}] shard {i}/{len(shards)} {name}: {count} clips", flush=True)

        original = pd.read_csv(original_path(data, split), sep="\t", quoting=3,
                               keep_default_na=False)
        starts = original.set_index("SENTENCE_NAME")["START"]
        real = load_annotations(data, split)
        real = real[(real["DURATION"] > 0) & real["TOKENS"].map(bool)]
        out_dir = processed / split
        out_dir.mkdir(parents=True, exist_ok=True)
        jobs = []
        for video, group in real.groupby("VIDEO_NAME"):
            names = original.loc[original["VIDEO_NAME"] == video, "SENTENCE_NAME"]
            clips = [(n, float(starts[n])) for n in names]
            sentences = list(zip(group["SENTENCE_NAME"], group["START_REALIGNED"],
                                 group["END_REALIGNED"]))
            jobs.append((str(interim), str(out_dir), clips, sentences, cfg["fps"],
                         data["fps"], cfg["min_coverage"]))
        results = []
        with ProcessPoolExecutor(workers) as pool:
            for i, rows in enumerate(pool.map(stitch_video, jobs, chunksize=8), 1):
                results.extend(rows)
                if i % 200 == 0 or i == len(jobs):
                    print(f"[{split}] stitched {i}/{len(jobs)} videos", flush=True)
        for stale in {p.stem for p in out_dir.glob("*.npz")} - {n for n, _, k in results if k}:
            (out_dir / f"{stale}.npz").unlink()  # a stricter threshold than an earlier run
        coverage = np.array([c for _, c, _ in results])
        kept = sum(k for _, _, k in results)
        summary[split] = {"annotated": len(real), "kept": kept,
                          "median_coverage": round(float(np.median(coverage)), 3)}
        print(f"[{split}] kept {kept} of {len(real)} sentences "
              f"(coverage >= {cfg['min_coverage']}); median coverage {summary[split]['median_coverage']}")

    vocab = build_vocab(load_annotations(data, "train"), cfg["vocab_size"])
    vocab_path = data["processed"] / "splits" / "vocab_openpose.txt"
    vocab_path.parent.mkdir(parents=True, exist_ok=True)
    vocab_path.write_text("\n".join(vocab) + "\n", newline="\n")
    metadata = processed / "metadata.json"
    metadata.write_text(json.dumps({
        "source": "openpose", "keypoints": "How2Sign OpenPose BODY_25 + hands, pre-extracted",
        "source_hub": data["source_hub"], "clip_fps": cfg["fps"], "fps": data["fps"],
        "min_coverage": cfg["min_coverage"], "vocab_size": cfg["vocab_size"],
        "timing": "clips stitched on the video timeline, re-cut at the realigned timestamps",
        "frame_size": [WIDTH, HEIGHT], "splits": summary}, indent=2) + "\n", newline="\n")
    record([original_path(data, s) for s in splits] + [processed / s for s in splits]
           + [metadata, vocab_path])
    print("Recorded hashes in data/manifest.json")


def main() -> None:
    """Download shards or convert them."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("download", "convert"):
        command = commands.add_parser(name)
        command.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
        command.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    data = load_config()["data"]
    if args.command == "download":
        download(data, args.splits, args.workers)
    else:
        convert(data, args.splits, args.workers)


if __name__ == "__main__":
    main()
