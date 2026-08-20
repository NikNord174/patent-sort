"""Assemble one labeled dataset row per patent."""
from pathlib import Path

import pandas as pd

from src.datatools import tables

DATASET_COLUMNS = ["patent_id", "grant_date", "label", "abstract"]
CPC_FILE = "g_cpc_current.tsv.zip"
PATENT_FILE = "g_patent.tsv.zip"
ABSTRACT_FILE = "g_patent_abstract.tsv.zip"


def build(raw_dir: Path, classes: list[str],
          start: str, end: str) -> tuple[pd.DataFrame, dict]:
    """Build one labeled row per patent and count what was dropped.

    Args:
        raw_dir (Path): Directory holding the three table archives.
        classes (list[str]): The Y02 subclasses the config names.
        start (str): First grant date kept, YYYY-MM-DD.
        end (str): Last grant date kept, YYYY-MM-DD.

    Returns:
        tuple[pd.DataFrame, dict]: The labeled dataset and drop counts.
    """
    labels, stats = tables.y02_single_labels(raw_dir / CPC_FILE)
    unknown = set(labels.values()) - set(classes)
    if unknown:
        raise ValueError(f"subclasses outside the config: {unknown}")

    dates, outside = tables.grant_dates(
        raw_dir / PATENT_FILE, set(labels), start, end)
    rows = [
        (patent, dates[patent], labels[patent], abstract)
        for patent, abstract
        in tables.abstracts(raw_dir / ABSTRACT_FILE, set(dates))
        if abstract]
    frame = pd.DataFrame(rows, columns=DATASET_COLUMNS).sort_values(
        ["grant_date", "patent_id"], ignore_index=True)
    with_text = len(frame)
    # Patent families reuse the parent's abstract verbatim, and 20.2%
    # of test-year patents carried text already granted earlier - a
    # memory test, not generalization. Keep the earliest grant of each
    # family; the frame is date-sorted, so "first" is earliest.
    frame = frame.drop_duplicates("abstract", ignore_index=True)
    # y02 = multi_subclass + outside_window + missing + duplicate + kept
    stats.update({
        "outside_window": outside,
        "missing_abstract": len(dates) - with_text,
        "duplicate_abstract": with_text - len(frame),
        "kept": len(frame),
    })
    return frame, stats
