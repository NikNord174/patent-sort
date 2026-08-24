"""Build the 2025-26 epilogue holdout from the ODP products.

Spec lives in the week-plan note: labels and dates from the CPC
Master Classification File (current view), abstracts from the weekly
bibliographic files, a measured maturity cut, the single-subclass
rule, and the forward-leakage dedup against the pinned corpus.
Writes data/epilogue.parquet. Runs once, after the test year is
spent.
"""
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from src.datatools.config import load_config
from src.datatools.loading import read_corpus
from src.datatools.odp import (
    best_weeklies, maturity_cut, mcf_records, weekly_abstracts)
from src.datatools.store import write_parquet

ODP_DIR = Path("data/odp")
EPILOGUE_PATH = Path("data/epilogue.parquet")
# Chunks from here cover every grant from 2024-01-01 on: patent
# numbers reached ~11.86M that month, and the margin is cheap
START_NUMBER = 11_750_000
# The frozen 12/2024 release's count of 2024 grants carrying any
# Y02 tag (gate measurement) - the label-drift comparison baseline
FROZEN_2024_Y02 = 28_868


def main() -> None:
    config = load_config()
    archive = next(ODP_DIR.glob("US_Grant_CPC_MCF_XML_*.zip"))

    dates, subclasses = {}, defaultdict(set)
    for number, date, y02 in mcf_records(archive, START_NUMBER):
        if date >= "2024-01-01" and y02:
            dates[number] = date
            subclasses[number] = y02

    in_2024 = sum(1 for date in dates.values() if date < "2025-01-01")
    drift = in_2024 / FROZEN_2024_Y02 - 1
    print("== label drift, the byproduct ==")
    print(f"2024 grants with any Y02: frozen release "
          f"{FROZEN_2024_Y02:,}, 2026-08 MCF {in_2024:,} "
          f"({drift:+.1%} after 20 months of reclassification)")

    monthly = Counter(date[:7] for date in dates.values()
                      if date >= "2025-01-01")
    cut = maturity_cut(monthly)
    print("\n== monthly Y02 grants, 2025 on ==")
    for month in sorted(monthly):
        marker = "  <- cut" if month == cut else ""
        print(f"{month}  {monthly[month]:>6,}{marker}")

    window = {number: date for number, date in dates.items()
              if "2025-01-01" <= date <= f"{cut}-31"}
    labels = {number: subclasses[number].copy().pop()
              for number in window
              if len(subclasses[number]) == 1}
    multi = len(window) - len(labels)

    texts = {}
    for path in best_weeklies(ODP_DIR):
        for number, abstract in weekly_abstracts(path, set(labels)):
            texts[number] = abstract
    missing = len(labels) - len(texts)

    frame = pd.DataFrame(
        {"patent_id": number, "grant_date": window[number],
         "label": labels[number], "abstract": texts[number]}
        for number in sorted(texts, key=lambda n: (window[n], n)))
    known = set(read_corpus()["abstract"])
    fresh = ~frame["abstract"].isin(known)
    corpus_leak = int((~fresh).sum())
    frame = frame[fresh]
    before = len(frame)
    frame = frame.drop_duplicates("abstract", ignore_index=True)
    internal = before - len(frame)

    print(f"\n== epilogue build, window 2025-01-01..{cut} ==")
    print(f"Y02 patents in window: {len(window):,}")
    print(f"dropped, more than one subclass: {multi:,} "
          f"({multi / len(window):.1%})")
    print(f"dropped, no abstract found: {missing:,}")
    print(f"dropped, abstract already in the corpus: {corpus_leak:,}")
    print(f"dropped, family duplicate inside the epilogue: "
          f"{internal:,}")
    print(f"kept: {len(frame):,}")
    print(frame["label"].value_counts().to_string())
    unknown = set(frame["label"]) - set(config["classes"])
    if unknown:
        raise ValueError(f"subclasses outside the config: {unknown}")

    write_parquet(frame, EPILOGUE_PATH)
    print(f"\nsaved {EPILOGUE_PATH}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"failed: {error!r}", file=sys.stderr)
        sys.exit(1)
