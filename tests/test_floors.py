import numpy as np
import pandas as pd

from scripts.evaluate import floor_predictions, score_table
from src.baselines.floors import keyword_rules, majority, stratified

TRAIN_LABELS = pd.Series(["Y02E"] * 3 + ["Y02C"] * 2)


def test_majority_repeats_the_commonest_label() -> None:
    assert list(majority(TRAIN_LABELS, 2)) == ["Y02E", "Y02E"]


def test_stratified_is_seeded_and_draws_training_labels() -> None:
    first = stratified(TRAIN_LABELS, 50, seed=0)
    again = stratified(TRAIN_LABELS, 50, seed=0)
    assert list(first) == list(again)
    assert set(first) <= set(TRAIN_LABELS)


def test_keywords_pick_the_obvious_class() -> None:
    abstracts = pd.Series(["A photovoltaic module tracks the sun."])
    assert keyword_rules(abstracts, "Y02T")[0] == "Y02E"


def test_keywords_fall_back_without_a_match() -> None:
    abstracts = pd.Series(["Nothing relevant here."])
    assert keyword_rules(abstracts, "Y02T")[0] == "Y02T"


def test_keyword_tie_goes_to_the_rarer_class() -> None:
    abstracts = pd.Series(["Flue gas shades the solar array."])
    assert keyword_rules(abstracts, "Y02T")[0] == "Y02C"


def test_score_table_shapes_and_majority_accuracy() -> None:
    rows = pd.DataFrame({
        "abstract": ["solar array", "vehicle engine", "plain text"],
        "label": ["Y02E", "Y02T", "Y02E"],
    })
    table = score_table(
        floor_predictions(TRAIN_LABELS, rows), rows["label"])
    assert list(table.index) == ["majority", "stratified",
                                 "keyword-rules"]
    assert list(table.columns) == ["accuracy", "macro_f1"]
    assert table.loc["majority", "accuracy"] == np.float64(2 / 3)
