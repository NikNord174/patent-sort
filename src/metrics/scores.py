"""Score one set of predictions.

Wrappers around sklearn metrics that return a one-row summary, a
per-class table and a row-normalized confusion table.
"""
import pandas as pd
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score,
    precision_recall_fscore_support)


def summary(actual: pd.Series, predicted: pd.Series) -> dict:
    return {
        "accuracy": accuracy_score(actual, predicted),
        # Never-predicted classes are expected at 38:1: score zero
        "macro_f1": f1_score(
            actual, predicted, average="macro", zero_division=0),
    }


def per_class(actual: pd.Series, predicted: pd.Series,
              labels: list[str]) -> pd.DataFrame:
    """Score precision, recall, F1 and true-patent count per label."""
    precision, recall, f1, support = precision_recall_fscore_support(
        actual, predicted, labels=labels, zero_division=0)
    return pd.DataFrame(
        {"precision": precision, "recall": recall, "f1": f1,
         "support": support},
        index=pd.Index(labels, name="label"))


def confusion(actual: pd.Series, predicted: pd.Series,
              labels: list[str]) -> pd.DataFrame:
    """Build row-normalized confusion shares per true class."""
    # Rows sum to one: raw counts would be all Y02E at 38:1
    shares = confusion_matrix(
        actual, predicted, labels=labels, normalize="true")
    return pd.DataFrame(
        shares, index=pd.Index(labels, name="true"),
        columns=pd.Index(labels, name="predicted"))
