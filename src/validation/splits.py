"""Train, validation and test membership for the corpus.

The temporal split cuts at calendar dates; the random split reuses
the same set sizes with shuffled membership.
"""
from datetime import date

import numpy as np
import pandas as pd

from src.datatools.config import parse_day

SETS = ("train", "val", "test")


def _boundary(value: str | date) -> str:
    return parse_day(value).isoformat()


def temporal_split(grant_dates: pd.Series, val_start: str | date,
                   test_start: str | date) -> pd.DataFrame:
    """Build boolean membership columns aligned to grant_dates' index.

    Grant dates are ISO strings; they order lexicographically, so the
    cuts compare strings directly.
    """
    val_start = _boundary(val_start)
    test_start = _boundary(test_start)
    if val_start >= test_start:
        raise ValueError(f"val must precede test: {val_start} "
                         f">= {test_start}")
    return pd.DataFrame({
        "train": grant_dates < val_start,
        "val": (grant_dates >= val_start) & (grant_dates < test_start),
        "test": grant_dates >= test_start,
    })


def random_split(grant_dates: pd.Series, val_start: str | date,
                 test_start: str | date, seed: int) -> pd.DataFrame:
    """Reuse the temporal set sizes with shuffled membership."""
    # Comparison arm for the drift experiment only: never the result
    counts = temporal_split(grant_dates, val_start, test_start).sum()
    order = np.random.default_rng(seed).permutation(len(grant_dates))
    assigned = np.empty(len(grant_dates), dtype=object)
    train_end = counts["train"]
    val_end = train_end + counts["val"]
    assigned[order[:train_end]] = "train"
    assigned[order[train_end:val_end]] = "val"
    assigned[order[val_end:]] = "test"
    return pd.DataFrame(
        {name: assigned == name for name in SETS},
        index=grant_dates.index)
