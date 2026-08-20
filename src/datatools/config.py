"""Load the pipeline config and define the shared data paths."""
from pathlib import Path
from datetime import date, datetime

import yaml

CONFIG_PATH = Path("configs/config.yaml")
RAW_DIR = Path("data/raw")
DATASET_PATH = Path("data/dataset.parquet")
MANIFEST_PATH = Path("data/manifest.csv.gz")


def load_config(path: str | Path = CONFIG_PATH) -> dict:
    with Path(path).open() as config_file:
        return yaml.safe_load(config_file)


def parse_day(value: str | date | datetime) -> date:
    """Parse an ISO string or a date-like value into a date."""
    # Unquoted YAML dates arrive parsed already: config values come in
    # as dates, command-line values as strings
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(value)
