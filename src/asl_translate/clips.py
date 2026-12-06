"""Cut one MP4 per sentence for SHuBERT's preprocessing (the DEEP approach).

SHuBERT's scripts expect one video file per sentence, while feature extraction elsewhere in
this package reads frames straight from the shards. This writes clips at data.fps (15),
matching the ~15 fps SHuBERT was trained on, to interim/clips/<split>/<SENTENCE_NAME>.mp4.

    uv run python -m asl_translate.clips --split smoke_val --limit 1
    uv run python -m asl_translate.clips --split smoke_train
    uv run python -m asl_translate.clips --split smoke_val
    uv run python -m asl_translate.clips --split sports_train   # Sports and Fitness subset
    uv run python -m asl_translate.clips --split all_train --shard 0 --num_shards 100  # one array task

Shards are read from raw/ when cached, otherwise streamed from the pinned mirror.
Existing clips are skipped, so the command can be repeated to resume.
"""
import argparse
import shutil
import tempfile
import zipfile
from pathlib import Path

import cv2

from asl_translate.config import load_config
from asl_translate.data import DataManager, load_annotations
from asl_translate.features import read_split
from asl_translate.video import open_shard, read_frames


def read_list(data: dict, name: str) -> list[str]:
    """A split list's sentence names: checksum-verified via the manifest when it is registered
    there, otherwise read straight from processed/splits/<name>.txt (e.g. all_train, sports_*),
    with a note, so new lists can be used before the processed data is re-published."""
    try:
        return read_split(data, name)
    except (SystemExit, KeyError, FileNotFoundError):
        path = data["processed"] / "splits" / f"{name}.txt"
        if not path.exists():
            raise SystemExit(f"No split list {path}; create it first")
        print(f"note: {name} is not in manifest.json; reading {path} directly")
        return [line for line in path.read_text().split() if line]


def annotation_split(split: str) -> str:
    """Map a split list name (e.g. smoke_train, sports_val, all_train) to its annotation split."""
    return split.removeprefix("smoke_").removeprefix("sports_").removeprefix("all_")


def write_clip(video: Path, out: Path, fps: int, start: float, end: float) -> int:
    """Write the frames between start and end seconds to out at fps; return the frame count."""
    writer, count = None, 0
    partial = out.with_suffix(".partial.mp4")
    try:
        for _, frame in read_frames(video, fps, start=start, end=end):
            if writer is None:
                height, width = frame.shape[:2]
                writer = cv2.VideoWriter(str(partial), cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps, (width, height))
            writer.write(frame)
            count += 1
    finally:
        if writer is not None:
            writer.release()
    if count:
        partial.replace(out)
    else:
        partial.unlink(missing_ok=True)
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="smoke_val",
                        help="split list in processed/splits, e.g. smoke_train, smoke_val, val")
    parser.add_argument("--limit", type=int, default=None, help="cut at most this many sentences")
    parser.add_argument("--shard", type=int, default=0, help="this task's shard (0-based)")
    parser.add_argument("--num_shards", type=int, default=1, help="total shards, e.g. a job array's size")
    args = parser.parse_args()

    data = load_config()["data"]
    split = annotation_split(args.split)
    # Shard by whole video, so each video's shard file is read by only one task.
    all_names = read_list(data, args.split)
    full = load_annotations(data, annotation_split(args.split)).set_index("SENTENCE_NAME")
    videos = sorted(full.loc[all_names, "VIDEO_NAME"].unique())
    mine = set(videos[args.shard :: args.num_shards])
    names = [n for n in all_names if full.loc[n, "VIDEO_NAME"] in mine][: args.limit]
    df = load_annotations(data, split).set_index("SENTENCE_NAME").loc[names]
    index = DataManager(data).load_video_index()[split]
    out_dir = data["interim"] / "clips" / split
    out_dir.mkdir(parents=True, exist_ok=True)

    todo = df[[not (out_dir / f"{name}.mp4").exists() for name in df.index]]
    print(f"{args.split} shard {args.shard + 1}/{args.num_shards}: {len(names)} sentences, "
          f"{len(todo)} to cut -> {out_dir}")
    missing, failed = [], []
    for video_name, rows in todo.groupby("VIDEO_NAME"):
        if video_name not in index:  # not in the mirror: skip its sentences, keep going
            missing.append(video_name)
            print(f"  {video_name}: not in the video index, {len(rows)} sentences skipped", flush=True)
            continue
        shard, member = index[video_name]
        try:
            with tempfile.TemporaryDirectory(dir=data["interim"]) as tmp:
                video = Path(tmp) / "video.mp4"
                with open_shard(data, shard) as f, zipfile.ZipFile(f) as archive, \
                        archive.open(member) as src, open(video, "wb") as dst:
                    shutil.copyfileobj(src, dst, length=1 << 22)
                for name, row in rows.iterrows():
                    n = write_clip(video, out_dir / f"{name}.mp4", data["shubert_clip_fps"],
                                   row["START_REALIGNED"], row["END_REALIGNED"])
                    print(f"  {name}: {n} frames" if n else f"  {name}: no frames, skipped",
                          flush=True)
        except Exception as e:  # noqa: BLE001 - skip unreadable videos and allow retries
            failed.append(video_name)
            print(f"  {video_name}: failed ({type(e).__name__}: {e}), skipped; rerun to retry",
                  flush=True)
    print(f"done: {len(missing)} videos not in the index, {len(failed)} failed", flush=True)


if __name__ == "__main__":
    main()
