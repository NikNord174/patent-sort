"""Write parquet files atomically."""
import os
from pathlib import Path

import pandas as pd


def write_parquet(frame: pd.DataFrame, path: Path) -> None:
    """Write under a temporary name, then rename onto the target."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    frame.to_parquet(temp, index=False)
    # os.replace is atomic within a filesystem: a reader sees either
    # the previous state or the new one
    os.replace(temp, path)
