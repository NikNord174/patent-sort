"""Measure confidence calibration of the model arms.

--arms classical: tfidf-plain probabilities and BM25 vote shares.
--arms distilbert: the transformer's probabilities, raw and after
temperature scaling fitted on the same split. Each group prints ECE
and reliability tables and saves its curves under docs/. Validation
is the default split; test is spent the moment its scores steer a
decision.
"""
import sys
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.models.bm25 import BM25Voter
from src.models.tfidf_logreg import build
from src.models.transformer import TransformerClassifier
from src.datatools.config import load_config
from src.datatools.loading import corpus_split
from src.metrics.calibration import ece, reliability_table
from src.models import temperature
from src.figures.style import BLUE, MUTED, SPINE, style

CLASSICAL_FIGURE = Path("docs/reliability_classical.png")
TRANSFORMER_FIGURE = Path("docs/reliability_transformer.png")


def diagram(tables: dict, path: Path) -> None:
    figure, axes = plt.subplots(figsize=(5, 5))
    axes.plot([0, 1], [0, 1], linestyle="--", color=SPINE,
              linewidth=1.2, label="perfectly calibrated")
    for (name, table), color in zip(
            tables.items(), (BLUE, "#1a1a19")):
        axes.plot(table["confidence"], table["accuracy"],
                  marker="o", markersize=4.5, linewidth=1.8,
                  color=color, label=name)
    axes.set_xlabel("claimed confidence", fontsize=10.5, color=MUTED)
    axes.set_ylabel("actual accuracy", fontsize=10.5, color=MUTED)
    axes.set_xlim(0, 1)
    axes.set_ylim(0, 1)
    axes.legend(loc="upper left", frameon=False, fontsize=9.5,
                labelcolor=MUTED)
    style(axes)
    axes.grid(axis="x", color="#e6e5e0", linewidth=0.8)
    figure.tight_layout()
    path.parent.mkdir(exist_ok=True)
    figure.savefig(path, dpi=150)


def report(name: str, confidence: pd.Series,
           correct: pd.Series) -> pd.DataFrame:
    print(f"\n== {name}: ECE {ece(confidence, correct):.4f} ==")
    table = reliability_table(confidence, correct)
    print(table.round(3).to_string())
    return table


def classical_curves(config: dict, train: pd.DataFrame,
                     rows: pd.DataFrame,
                     actual: np.ndarray) -> dict:
    model = build(config["model"]).fit(
        train["abstract"], train["label"])
    probabilities = model.predict_proba(rows["abstract"])
    tables = {"tfidf-plain": report(
        "tfidf-plain",
        pd.Series(probabilities.max(axis=1)),
        pd.Series(
            model.classes_[probabilities.argmax(axis=1)] == actual))}

    settings = config["bm25"]
    voter = BM25Voter(settings["min_df"], settings["neighbors"]).fit(
        train["abstract"], train["label"])
    votes, shares = voter.predict_share(rows["abstract"])
    name = f"bm25-k{settings['neighbors']}"
    tables[name] = report(
        name, pd.Series(shares), pd.Series(votes == actual))
    return tables


def transformer_curves(config: dict, train: pd.DataFrame,
                       rows: pd.DataFrame,
                       actual: np.ndarray) -> dict:
    model = TransformerClassifier(
        config["transformer"], config["classes"])
    checkpoint = config["transformer"].get("checkpoint")
    if checkpoint and Path(checkpoint).exists():
        model.load(checkpoint)
    else:
        model.fit(train["abstract"], train["label"])
    logits = model.predict_logits(rows["abstract"])
    # Temperature rescales confidence only: argmax, and therefore
    # accuracy, cannot change
    correct = pd.Series(
        model.classes[logits.argmax(axis=1)] == actual)

    tables = {"distilbert raw": report(
        "distilbert raw",
        pd.Series(temperature.scaled(logits, 1.0).max(axis=1)),
        correct)}
    fitted = temperature.fit(logits, rows["label"], model.classes)
    print(f"\nfitted temperature: {fitted:.3f}")
    tables[f"distilbert T={fitted:.2f}"] = report(
        f"distilbert T={fitted:.2f}",
        pd.Series(temperature.scaled(logits, fitted).max(axis=1)),
        correct)
    return tables


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"),
                        default="val")
    parser.add_argument("--arms", nargs="+",
                        choices=("classical", "distilbert"),
                        default=("classical",))
    parser.add_argument("--checkpoint", default=None,
                        help="reuse fitted transformer weights")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    config = load_config()
    if args.checkpoint:
        config["transformer"]["checkpoint"] = args.checkpoint
    dataset, sets = corpus_split(config)
    train = dataset[sets["train"]]
    rows = dataset[sets[args.split]]
    actual = rows["label"].to_numpy()

    if "classical" in args.arms:
        diagram(classical_curves(config, train, rows, actual),
                CLASSICAL_FIGURE)
        print(f"\nsaved {CLASSICAL_FIGURE}")
    if "distilbert" in args.arms:
        diagram(transformer_curves(config, train, rows, actual),
                TRANSFORMER_FIGURE)
        print(f"\nsaved {TRANSFORMER_FIGURE}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"failed: {error!r}", file=sys.stderr)
        sys.exit(1)
