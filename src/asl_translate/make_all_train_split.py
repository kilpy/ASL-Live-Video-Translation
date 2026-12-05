"""Write processed/splits/all_train.txt: every sentence in How2Sign's re-aligned training split.

    uv run python -m asl_translate.make_all_train_split

Uses the same annotation file the rest of the pipeline reads. Validation and test are untouched:
evaluation stays on the existing val list, whose videos never appear in How2Sign's train split.
"""
from asl_translate.config import load_config
from asl_translate.data import load_annotations


def main() -> None:
    data = load_config()["data"]
    df = load_annotations(data, "train")
    df = df[df["DURATION"] > 0]
    out = data["processed"] / "splits" / "all_train.txt"
    out.write_text("\n".join(sorted(df["SENTENCE_NAME"])) + "\n")
    print(f"{len(df)} sentences from {df['VIDEO_NAME'].nunique()} videos -> {out}")


if __name__ == "__main__":
    main()