"""Score the shipped models once on the 2025-26 epilogue.

The aging curve of models whose every decision was frozen before
this data existed: tfidf-plain refit on the pinned training years,
DistilBERT loaded from the shipped checkpoint. Scored once,
reported as measured.
"""
import sys
from pathlib import Path

import pandas as pd

from src.datatools.config import load_config
from src.datatools.loading import corpus_split
from src.metrics.scores import per_class, summary
from src.models.tfidf_logreg import build
from src.models.transformer import TransformerClassifier

EPILOGUE_PATH = Path("data/epilogue.parquet")
CHECKPOINT = Path("data/distilbert_100k.pt")
# The published reference points of the aging curve
HISTORY = {
    "tfidf-plain": {"val 2023": 0.7459, "test 2024": 0.7344},
    "distilbert-100000": {"val 2023": 0.7735, "test 2024": 0.7655},
}


def main() -> None:
    config = load_config()
    epilogue = pd.read_parquet(EPILOGUE_PATH)
    dataset, sets = corpus_split(config)
    train = dataset[sets["train"]]

    models = {
        "tfidf-plain": build(config["model"]).fit(
            train["abstract"], train["label"]),
        "distilbert-100000": TransformerClassifier(
            config["transformer"], config["classes"]).load(CHECKPOINT),
    }
    years = epilogue["grant_date"].str[:4]
    print(f"epilogue: {len(epilogue):,} patents, "
          f"{years.min()}..{years.max()}")
    for name, model in models.items():
        predicted = model.predict(epilogue["abstract"])
        scores = summary(epilogue["label"], predicted)
        curve = " -> ".join(
            f"{split} {value:.4f}"
            for split, value in HISTORY[name].items())
        print(f"\n== {name} ==")
        print(f"aging curve: {curve} -> epilogue "
              f"{scores['macro_f1']:.4f} "
              f"(accuracy {scores['accuracy']:.4f})")
        for year in sorted(years.unique()):
            rows = years == year
            year_scores = summary(
                epilogue.loc[rows, "label"], predicted[rows.to_numpy()])
            print(f"  {year}: macro-F1 {year_scores['macro_f1']:.4f} "
                  f"on {int(rows.sum()):,} patents")
        print(per_class(epilogue["label"], predicted,
                        config["classes"]).round(3).to_string())


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"failed: {error!r}", file=sys.stderr)
        sys.exit(1)
