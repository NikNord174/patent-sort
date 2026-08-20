"""Load the assembled corpus."""
from pathlib import Path

import pandas as pd

from src.datatools.config import DATASET_PATH


def read_corpus(path: Path = DATASET_PATH) -> pd.DataFrame:
    """Read the assembled dataset, failing with a next-step hint."""
    if not Path(path).exists():
        raise FileNotFoundError(
            f"{path} not found: run 'make download' and 'make dataset'")
    return pd.read_parquet(path)
