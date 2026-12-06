"""Read and sample frames from source videos."""
from pathlib import Path

import cv2
import numpy as np


def open_shard(data: dict, shard: str):
    """Open a local video shard or stream it from the pinned dataset revision."""
    local = data["raw"] / shard
    if local.exists():
        return open(local, "rb")
    from huggingface_hub import HfFileSystem

    hub = data["source_hub"]
    return HfFileSystem().open(f"datasets/{hub['repo']}@{hub['revision']}/{shard}", "rb")


def source_fps(path: Path) -> float:
    """Read and validate a video's native frame rate."""
    cap = cv2.VideoCapture(str(path))
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not cap.isOpened() or not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid video or frame rate: {path}")
        return fps
    finally:
        cap.release()


def read_source_frames(path: Path, start: float = 0, end: float | None = None, stride: int = 2):
    """Yield source frames in the aligned range, keeping one frame per `stride`."""
    if stride < 1 or start < 0 or (end is not None and end < start):
        raise ValueError("Invalid source frame range or stride")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        cap.release()
        raise ValueError(f"Invalid source frame rate in {path}")
    first = round(start * fps)
    last = end * fps if end is not None else float("inf")
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    index = first
    try:
        while index <= last:
            ok, frame = cap.read()
            if not ok:
                break
            if (index - first) % stride == 0:
                yield int(index / fps * 1000), frame
            index += 1
    finally:
        cap.release()




def cache_usage(root: Path) -> int:
    """Measure regular files in the dedicated cache without following symlinks."""
    total = 0
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Symlink is not allowed in the bounded cache: {path}")
        if path.is_file():
            total += path.stat().st_size
    return total


def copy_video_to_cache(archive, member: str, cache_dir: Path, limit: int) -> Path:
    """Copy one ZIP member into the cache, refusing to exceed the byte limit."""
    import os
    import tempfile

    cache_dir.mkdir(parents=True, exist_ok=True)
    info = archive.getinfo(member)
    if info.is_dir() or info.file_size + cache_usage(cache_dir) > limit:
        raise ValueError(f"Video {member} does not fit within the bounded cache")
    fd, name = tempfile.mkstemp(prefix="video-", suffix=".mp4", dir=cache_dir)
    target = Path(name)
    try:
        with os.fdopen(fd, "wb") as dst, archive.open(info) as src:
            remaining = info.file_size
            while remaining:
                block = src.read(min(1 << 20, remaining))
                if not block:
                    raise ValueError(f"Incomplete ZIP member: {member}")
                dst.write(block)
                remaining -= len(block)
        return target
    except BaseException:
        target.unlink(missing_ok=True)
        raise


def copy_stream_to_cache(stream, cache_dir: Path, expected_size: int, expected_sha256: str,
                         limit: int) -> Path:
    """Cache one archive with a byte ceiling and validate its expected SHA-256."""
    import hashlib
    import os
    import tempfile

    cache_dir.mkdir(parents=True, exist_ok=True)
    if expected_size < 0 or cache_usage(cache_dir) + expected_size > limit:
        raise ValueError("Archive does not fit within the bounded cache")
    fd, name = tempfile.mkstemp(prefix="shard-", suffix=".zip", dir=cache_dir)
    target = Path(name)
    digest, written = hashlib.sha256(), 0
    try:
        with os.fdopen(fd, "wb") as dst:
            while block := stream.read(1 << 20):
                written += len(block)
                if written > expected_size or cache_usage(cache_dir) + len(block) > limit:
                    raise ValueError("Archive exceeds its declared size or the cache limit")
                dst.write(block)
                digest.update(block)
        if written != expected_size or digest.hexdigest() != expected_sha256:
            raise ValueError("Archive size or checksum does not match the pinned source")
        return target
    except BaseException:
        target.unlink(missing_ok=True)
        raise
