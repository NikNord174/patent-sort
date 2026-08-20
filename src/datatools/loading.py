"""Load the assembled corpus with its split membership."""
from pathlib import Path

import pandas as pd

from src.datatools.config import DATASET_PATH
from src.validation.splits import temporal_split


def read_corpus(path: Path = DATASET_PATH) -> pd.DataFrame:
    """Read the assembled dataset, failing with a next-step hint."""
    if not Path(path).exists():
        raise FileNotFoundError(
            f"{path} not found: run 'make download' and 'make dataset'")
    return pd.read_parquet(path)


def corpus_split(config: dict, path: Path = DATASET_PATH) \
        -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the dataset and build its temporal split membership.

    Args:
        config (dict): Full config with the split section.
        path (Path): Dataset location. Defaults to DATASET_PATH.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: The dataset and the
            boolean train/val/test membership aligned to it.
    """
    dataset = read_corpus(path)
    sets = temporal_split(dataset["grant_date"],
                          config["split"]["val_start"],
                          config["split"]["test_start"])
    return dataset, sets
