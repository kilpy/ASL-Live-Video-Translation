"""Prepare an auditable Sports and Fitness candidate list without changing existing splits."""

import argparse
import hashlib
import json
import os
import urllib.request
from pathlib import Path

import pandas as pd

from asl_translate.config import load_config
from asl_translate.data import annotation_path, load_annotations

TOPIC_SOURCE = "https://doi.org/10.34810/DATA693"
TOPIC_FILES = {"train": 51923, "val": 51537, "test": 53222}
TOPIC_SHA256 = {'train': 'b51046edf809390b065a44fedcc9ec54b56bd228a54244972a3e2a64383d1b15',
                'val': '5bfa38f7f0bf88720b2ac6d453d622389c37a59803cd6e5b769c769d9395e2da',
                'test': '9b917ea4a7d053668ddef333bd5010c4280f641e3c87f853ae4c19ac200319e6'}


def download_topics(directory: Path) -> None:
    """Download the pinned public topic tables, validating each checksum."""
    directory.mkdir(parents=True, exist_ok=True)
    for split, file_id in TOPIC_FILES.items():
        path = directory / f'{split}.tsv'
        if path.exists():
            if hashlib.sha256(path.read_bytes()).hexdigest() != TOPIC_SHA256[split]:
                raise ValueError(f'Existing topic file differs from the pinned source: {path}')
            continue
        partial = path.with_suffix('.partial')
        try:
            urllib.request.urlretrieve(f'https://dataverse.csuc.cat/api/access/datafile/{file_id}', partial)
            if hashlib.sha256(partial.read_bytes()).hexdigest() != TOPIC_SHA256[split]:
                raise ValueError(f'Topic file checksum differs from the pinned source: {split}')
            os.replace(partial, path)
        finally:
            partial.unlink(missing_ok=True)


def audit_candidates(frames: dict[str, pd.DataFrame], topics: dict[str, pd.DataFrame],
                     index: dict[str, dict]) -> tuple[dict[str, pd.DataFrame], dict]:
    """Join direct topic labels and exclude videos with conflicting or missing labels."""
    results, report = {}, {}
    for split, annotations in frames.items():
        labels = topics[split][["id", "topic"]].dropna(subset=["topic"]).copy()
        if labels["id"].duplicated().any():
            raise ValueError(f"Duplicate topic IDs in {split}")
        if annotations["SENTENCE_NAME"].duplicated().any():
            raise ValueError(f"Duplicate annotation IDs in {split}")
        merged = annotations.merge(labels, how="left", left_on="SENTENCE_NAME", right_on="id",
                                   validate="one_to_one")
        per_video = merged.dropna(subset=["topic"]).groupby("VIDEO_ID")["topic"].nunique()
        conflicting = set(per_video[per_video > 1].index)
        missing_topic = merged["topic"].isna()
        is_conflict = merged["VIDEO_ID"].isin(conflicting)
        present_video = merged["VIDEO_NAME"].isin(index[split])
        enough_words = merged["TOKENS"].map(len) >= 10
        valid_duration = merged["DURATION"] > 0
        keep = merged["topic"].eq(1) & ~is_conflict & present_video & enough_words & valid_duration
        columns = ["SENTENCE_NAME", "VIDEO_ID", "VIDEO_NAME", "START_REALIGNED", "END_REALIGNED", "SENTENCE"]
        candidates = merged.loc[keep, columns].sort_values("SENTENCE_NAME").reset_index(drop=True)
        results[split] = candidates
        report[split] = {"annotation_rows": len(merged), "missing_topic_rows": int(missing_topic.sum()),
                         "conflicting_video_ids": sorted(conflicting),
                         "unavailable_video_rows": int((~present_video).sum()),
                         "candidate_sentences": len(candidates),
                         "candidate_videos": int(candidates["VIDEO_NAME"].nunique())}
    return results, report


def main() -> None:
    """Write preliminary lists; video frames must be checked before they are final."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topics", type=Path, required=True, help="directory with train/val/test TSVs")
    parser.add_argument('--download-topics', action='store_true', help='download pinned topic tables')
    parser.add_argument("--video-index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.download_topics:
        download_topics(args.topics)
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit("Output directory is not empty; choose a new directory")
    data = load_config()["data"]
    frames = {s: load_annotations(data, s) for s in data["splits"]}
    topic_paths = {s: args.topics / f"{s}.tsv" for s in data["splits"]}
    topics = {s: pd.read_csv(p, sep="\t") for s, p in topic_paths.items()}
    index = json.loads(args.video_index.read_text())
    candidates, report = audit_candidates(frames, topics, index)
    report = {"note": "Candidates only: source-video frame count is not yet verified.",
              "topic_source": TOPIC_SOURCE, "topic_file_ids": TOPIC_FILES,
              "topic_class": 1, "minimum_words": 10, "source_revision": data["source_hub"]["revision"],
              "video_index_sha256": hashlib.sha256(args.video_index.read_bytes()).hexdigest(),
              "annotation_sha256": {s: hashlib.sha256(annotation_path(data, s).read_bytes()).hexdigest()
                                    for s in data["splits"]},
              "topic_sha256": {s: hashlib.sha256(p.read_bytes()).hexdigest()
                               for s, p in topic_paths.items()},
              "splits": report}
    args.output.mkdir(parents=True, exist_ok=True)
    for split, frame in candidates.items():
        frame.to_csv(args.output / f"{split}.csv", index=False)
    report["candidate_sha256"] = {s: hashlib.sha256((args.output / f"{s}.csv").read_bytes()).hexdigest()
                                   for s in candidates}
    (args.output / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
