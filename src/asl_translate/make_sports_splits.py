"""Write Sports and Fitness split lists from the published metadata.

    uv run python -m asl_translate.make_sports_splits

Downloads sports/metadata.csv from the processed dataset (pinned to data.processed_hub's
revision) and writes processed/splits/sports_{train,val,test}.txt, one SENTENCE_NAME per line,
the same format as the other split lists. Sentence IDs are How2Sign's own, so clips.py and the
re-aligned annotations work for them unchanged.
"""
import pandas as pd
from huggingface_hub import hf_hub_download

from asl_translate.config import load_config


def main() -> None:
    data = load_config()["data"]
    hub = data["processed_hub"]
    path = hf_hub_download(hub["repo"], "sports/metadata.csv", repo_type="dataset",
                           revision=hub["revision"])
    df = pd.read_csv(path)
    out = data["processed"] / "splits"
    out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        names = sorted(df.loc[df["split"] == split, "sentence_id"])
        (out / f"sports_{split}.txt").write_text("\n".join(names) + "\n")
        print(f"sports_{split}: {len(names)} sentences -> {out / f'sports_{split}.txt'}")


if __name__ == "__main__":
    main()