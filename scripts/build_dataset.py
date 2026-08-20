"""Assemble the labeled dataset and its manifest from the raw tables.

Reads the three zipped tables under data/raw, writes the dataset
parquet (kept local) and the committed manifest of patent ids and
labels.
"""
import sys

from src.datatools.config import (
    DATASET_PATH, MANIFEST_PATH, RAW_DIR, load_config, parse_day)
from src.datatools.dataset import build
from src.datatools.store import write_parquet


def main() -> None:
    config = load_config()
    window = config["window"]
    dataset, stats = build(
        RAW_DIR, config["classes"],
        parse_day(window["start"]).isoformat(),
        parse_day(window["end"]).isoformat())
    write_parquet(dataset, DATASET_PATH)
    # The manifest pins the exact patents behind the published numbers:
    # CPC assignments move as examiners reclassify old patents
    manifest = dataset[["patent_id", "label"]].sort_values("patent_id")
    # Zeroed mtime keeps rebuilds byte-identical
    manifest.to_csv(
        MANIFEST_PATH, index=False,
        compression={"method": "gzip", "mtime": 0})

    total = stats["y02_patents"]
    multi = stats["multi_subclass"]
    print(f"Y02 patents: {total}")
    print(f"dropped, more than one subclass: {multi} "
          f"({multi / total:.1%})")
    print(f"dropped, outside the window: {stats['outside_window']}")
    print(f"dropped, missing abstract: {stats['missing_abstract']}")
    print(f"dropped, family duplicate abstract: "
          f"{stats['duplicate_abstract']}")
    print(f"kept: {stats['kept']}")
    print(dataset["label"].value_counts().to_string())


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"failed: {error!r}", file=sys.stderr)
        sys.exit(1)
