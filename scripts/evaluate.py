"""Score the floors and any requested model arms on one split.

Scores majority, stratified and keyword-rule floors and, with
--model, TF-IDF arms on the validation or test set of the temporal
split. Validation is the default; test is spent the moment its
scores steer a decision. Model arms report their measured costs.
"""
import sys
import argparse
from pathlib import Path

import pandas as pd

from src.datatools.config import load_config
from src.datatools.loading import corpus_split
from src.metrics.costs import measure
from src.metrics.scores import per_class, summary
from src.models.bm25 import BM25Voter
from src.models.tfidf_logreg import ARMS, build
from src.models.transformer import TransformerClassifier
from src.baselines.floors import keyword_rules, majority, stratified

SEED = 0
MODEL_ARMS = ARMS + ("bm25", "distilbert")


def floor_predictions(train_labels: pd.Series,
                      rows: pd.DataFrame) -> dict:
    return {
        "majority": majority(train_labels, len(rows)),
        "stratified": stratified(train_labels, len(rows), SEED),
        "keyword-rules": keyword_rules(
            rows["abstract"], train_labels.value_counts().idxmax()),
    }


def _builder(arm: str, config: dict, train: pd.DataFrame) -> tuple:
    """Name one arm and close over its training call."""
    if arm == "bm25":
        settings = config["bm25"]

        def fit() -> BM25Voter:
            return BM25Voter(
                settings["min_df"], settings["neighbors"]).fit(
                train["abstract"], train["label"])
        return f"bm25-k{settings['neighbors']}", fit

    if arm == "distilbert":
        settings = config["transformer"]
        checkpoint = settings.get("checkpoint")

        def fit() -> TransformerClassifier:
            model = TransformerClassifier(settings, config["classes"])
            if checkpoint and Path(checkpoint).exists():
                # The exam reuses the once-fitted weights: a killed
                # run costs one fit at most, never twice
                return model.load(checkpoint)
            model.fit(train["abstract"], train["label"])
            if checkpoint:
                model.save(checkpoint)
            return model
        size = settings["train_subsample"] or "full"
        return f"distilbert-{size}", fit

    def fit():
        return build(config["model"], arm).fit(
            train["abstract"], train["label"])
    return f"tfidf-{arm}", fit


def model_predictions(arms: list[str], config: dict,
                      train: pd.DataFrame,
                      texts: pd.Series) -> tuple[dict, dict]:
    predictions, costs = {}, {}
    for arm in arms:
        name, fit = _builder(arm, config, train)
        predictions[name], costs[name] = measure(
            fit, lambda model: model.predict(texts), len(texts))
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
    parser.add_argument("--model", nargs="+", choices=MODEL_ARMS,
                        metavar="ARM", default=(),
                        help="arms to train and score: "
                             f"{', '.join(MODEL_ARMS)} (minutes "
                             "each, so opt-in)")
    parser.add_argument("--neighbors", type=int, default=None,
                        help="override bm25 neighbourhood size")
    parser.add_argument("--subsample", type=int, default=None,
                        help="override transformer training subsample "
                             "(0 = full training set)")
    parser.add_argument("--detail", action="store_true",
                        help="print the per-class table of every "
                             "scored approach")
    parser.add_argument("--checkpoint", default=None,
                        help="path to reuse (or create) fitted "
                             "transformer weights")
    parser.add_argument("--save", action="store_true",
                        help="write predictions to "
                             "data/predictions_<split>.parquet for "
                             "the figure scripts")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    config = load_config()
    if args.neighbors:
        config["bm25"]["neighbors"] = args.neighbors
    if args.subsample is not None:
        config["transformer"]["train_subsample"] = args.subsample
    if args.checkpoint:
        config["transformer"]["checkpoint"] = args.checkpoint
    dataset, sets = corpus_split(config)
    train = dataset[sets["train"]]
    rows = dataset[sets[args.split]]

    predictions = floor_predictions(train["label"], rows)
    modeled, costs = model_predictions(
        args.model, config, train, rows["abstract"])
    predictions.update(modeled)
    print(f"{args.split}: {len(rows)} patents, "
          f"train: {len(train)} patents")
    table = score_table(predictions, rows["label"], costs)
    print(table.round(4).to_string(na_rep=""))
    if args.save:
        path = Path(f"data/predictions_{args.split}.parquet")
        if path.exists():
            # Merge, so arms can be scored in separate runs and a
            # killed run only costs its own arm
            saved = pd.read_parquet(path)
            if not (saved["patent_id"].to_numpy()
                    == rows["patent_id"].to_numpy()).all():
                raise ValueError(f"{path} rows do not match the split")
        else:
            saved = pd.DataFrame({
                "patent_id": rows["patent_id"].to_numpy(),
                "actual": rows["label"].to_numpy()})
        for name, predicted in predictions.items():
            saved[name] = predicted
        saved.to_parquet(path, index=False)
        print(f"saved {path}: {list(saved.columns)}")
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
