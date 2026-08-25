"""Draw where one arm's misses go, from saved predictions.

Reads the predictions parquet written by evaluate --save (so the
expensive arms never refit just for a figure), prints the
row-normalized confusion matrix and saves it to docs/.
"""
import sys
import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from src.metrics.scores import confusion
from src.datatools.config import load_config
from src.figures.style import MUTED, readable

PREDICTIONS_DIR = Path("data")


def diagram(shares: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(figsize=(7, 6.4))
    axes.imshow(shares, cmap="Blues", vmin=0, vmax=1)
    axes.set_xticks(range(len(shares)), readable(shares.columns),
                    rotation=45, ha="right", fontsize=9)
    axes.set_yticks(range(len(shares)), readable(shares.index),
                    fontsize=9)
    axes.tick_params(colors=MUTED, length=0)
    for row in range(len(shares)):
        for col in range(len(shares)):
            value = shares.iat[row, col]
            # Skip near-zero cells: a grid of 0.00 buries the story
            if value < 0.005:
                continue
            axes.text(col, row, f"{value:.2f}", ha="center",
                      va="center", fontsize=8,
                      color="white" if value > 0.5 else "black")
    axes.set_xlabel("predicted", fontsize=10.5, color=MUTED)
    axes.set_ylabel("true", fontsize=10.5, color=MUTED)
    figure.tight_layout()
    path.parent.mkdir(exist_ok=True)
    figure.savefig(path, dpi=150)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"),
                        default="val")
    parser.add_argument("--arm", default="distilbert-100000",
                        help="prediction column to draw")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    config = load_config()
    path = PREDICTIONS_DIR / f"predictions_{args.split}.parquet"
    if not path.exists():
        sys.exit(f"{path} not found: run evaluate --save first")
    frame = pd.read_parquet(path)
    if args.arm not in frame.columns:
        sys.exit(f"no column {args.arm} in {path}; "
                 f"have: {list(frame.columns)}")

    shares = confusion(
        frame["actual"], frame[args.arm], config["classes"])
    print(f"{args.split}: {len(frame)} patents, arm {args.arm}")
    print(shares.round(3).to_string())
    figure_path = Path(
        f"docs/confusion_{args.arm}_{args.split}.png")
    diagram(shares, figure_path)
    print(f"saved {figure_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"failed: {error!r}", file=sys.stderr)
        sys.exit(1)
