"""Measure confidence calibration of the classical arms.

Trains tfidf-plain and the BM25 voter, compares their claimed
confidence (predicted probability, winning vote share) against
observed accuracy on the chosen split, prints ECE and saves both
reliability curves to docs/reliability_classical.png. Validation is
the default. Temperature scaling stays in reserve for the
transformer; logreg trains on log-loss and slice 1 showed scaling
worsens an already-honest model.
"""
import sys
import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from src.models.bm25 import BM25Voter
from src.models.tfidf_logreg import build
from src.datatools.config import load_config
from src.datatools.loading import corpus_split
from src.metrics.calibration import ece, reliability_table

FIGURE_PATH = Path("docs/reliability_classical.png")


def diagram(tables: dict, path: Path) -> None:
    figure, axes = plt.subplots(figsize=(5, 5))
    axes.plot([0, 1], [0, 1], linestyle="--", color="0.6",
              label="perfectly calibrated")
    for (name, table), color in zip(
            tables.items(), ("tab:blue", "tab:orange")):
        axes.plot(table["confidence"], table["accuracy"],
                  marker="o", color=color, label=name)
    axes.set_xlabel("claimed confidence")
    axes.set_ylabel("actual accuracy")
    axes.set_xlim(0, 1)
    axes.set_ylim(0, 1)
    axes.grid(color="0.9")
    axes.legend(loc="upper left")
    figure.tight_layout()
    path.parent.mkdir(exist_ok=True)
    figure.savefig(path, dpi=150)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"),
                        default="val")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    config = load_config()
    dataset, sets = corpus_split(config)
    train = dataset[sets["train"]]
    rows = dataset[sets[args.split]]
    actual = rows["label"].to_numpy()

    model = build(config["model"]).fit(
        train["abstract"], train["label"])
    probabilities = model.predict_proba(rows["abstract"])
    tfidf_confidence = pd.Series(probabilities.max(axis=1))
    tfidf_correct = pd.Series(
        model.classes_[probabilities.argmax(axis=1)] == actual)

    settings = config["bm25"]
    voter = BM25Voter(settings["min_df"], settings["neighbors"]).fit(
        train["abstract"], train["label"])
    votes, shares = voter.predict_share(rows["abstract"])
    bm25_confidence = pd.Series(shares)
    bm25_correct = pd.Series(votes == actual)

    tables = {}
    for name, confidence, correct in (
            ("tfidf-plain", tfidf_confidence, tfidf_correct),
            (f"bm25-k{settings['neighbors']}", bm25_confidence,
             bm25_correct)):
        print(f"\n== {name}: ECE "
              f"{ece(confidence, correct):.4f} ==")
        table = reliability_table(confidence, correct)
        print(table.round(3).to_string())
        tables[name] = table

    diagram(tables, FIGURE_PATH)
    print(f"\nsaved {FIGURE_PATH}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"failed: {error!r}", file=sys.stderr)
        sys.exit(1)
