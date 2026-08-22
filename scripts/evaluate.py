"""Score the floors and any requested model arms on one split.

Scores majority, stratified and keyword-rule floors and, with
--model, TF-IDF arms on the validation or test set of the temporal
split. Validation is the default; test is spent the moment its
scores steer a decision. Model arms report their measured costs.
"""
import sys
import argparse

import pandas as pd

from src.datatools.config import load_config
from src.datatools.loading import corpus_split
from src.metrics.costs import measure
from src.metrics.scores import per_class, summary
from src.models.tfidf_logreg import ARMS, build
from src.baselines.floors import keyword_rules, majority, stratified

SEED = 0


def floor_predictions(train_labels: pd.Series,
                      rows: pd.DataFrame) -> dict:
    return {
        "majority": majority(train_labels, len(rows)),
        "stratified": stratified(train_labels, len(rows), SEED),
        "keyword-rules": keyword_rules(
            rows["abstract"], train_labels.value_counts().idxmax()),
    }


def model_predictions(arms: list[str], config: dict,
                      train: pd.DataFrame,
                      texts: pd.Series) -> tuple[dict, dict]:
    predictions, costs = {}, {}
    for arm in arms:
        prediction, cost = measure(
            lambda arm=arm: build(config, arm).fit(
                train["abstract"], train["label"]),
            lambda model: model.predict(texts),
            len(texts))
        predictions[f"tfidf-{arm}"] = prediction
        costs[f"tfidf-{arm}"] = cost
    return predictions, costs


def score_table(predictions: dict, actual: pd.Series,
                costs: dict | None = None) -> pd.DataFrame:
    table = pd.DataFrame({
        name: summary(actual, predicted)
        for name, predicted in predictions.items()}).T
    if costs:
        # Floors carry no cost row and print blank there
        table = table.join(pd.DataFrame(costs).T)
    return table


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"),
                        default="val")
    parser.add_argument("--model", nargs="+", choices=ARMS,
                        metavar="ARM", default=(),
                        help="arms to train and score: "
                             f"{', '.join(ARMS)} (minutes each, "
                             "so opt-in)")
    parser.add_argument("--detail", action="store_true",
                        help="print the per-class table of every "
                             "scored approach")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    config = load_config()
    dataset, sets = corpus_split(config)
    train = dataset[sets["train"]]
    rows = dataset[sets[args.split]]

    predictions = floor_predictions(train["label"], rows)
    modeled, costs = model_predictions(
        args.model, config["model"], train, rows["abstract"])
    predictions.update(modeled)
    print(f"{args.split}: {len(rows)} patents, "
          f"train: {len(train)} patents")
    table = score_table(predictions, rows["label"], costs)
    print(table.round(4).to_string(na_rep=""))
    if args.detail:
        for name, predicted in predictions.items():
            print(f"\n== {name} ==")
            table = per_class(
                rows["label"], predicted, config["classes"])
            print(table.round(3).to_string())


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"failed: {error!r}", file=sys.stderr)
        sys.exit(1)
