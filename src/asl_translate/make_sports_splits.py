"""Write Sports and Fitness split lists from the published metadata.

    uv run python -m asl_translate.make_sports_splits                  # pinned revision
    uv run python -m asl_translate.make_sports_splits --revision main  # latest (prints its commit)

Downloads sports/metadata.csv from the processed dataset (pinned to data.processed_hub's
revision) and writes processed/splits/sports_{train,val,test}.txt, one SENTENCE_NAME per line,
the same format as the other split lists. Sentence IDs are How2Sign's own, so clips.py and the
re-aligned annotations work for them unchanged.
"""
import argparse

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

from asl_translate.config import load_config


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--revision", default=None,
                   help="dataset revision for sports/metadata.csv; default: data.processed_hub's pin. "
                        "The Sports files were added after that pin, so use main (or a commit hash).")
    a = p.parse_args()
    data = load_config()["data"]
    hub = data["processed_hub"]
    revision = a.revision or hub["revision"]
    commit = HfApi().dataset_info(hub["repo"], revision=revision).sha  # exact version, for the record
    path = hf_hub_download(hub["repo"], "sports/metadata.csv", repo_type="dataset", revision=commit)
    print(f"sports/metadata.csv from {hub['repo']} at commit {commit}")
    df = pd.read_csv(path)
    out = data["processed"] / "splits"
    out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        names = sorted(df.loc[df["split"] == split, "sentence_id"])
        (out / f"sports_{split}.txt").write_text("\n".join(names) + "\n")
        print(f"sports_{split}: {len(names)} sentences -> {out / f'sports_{split}.txt'}")


if __name__ == "__main__":
    main()