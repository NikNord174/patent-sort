"""Calibration of top-label confidence.

Reliability table of claimed confidence against observed accuracy,
and expected calibration error as their count-weighted mean gap.
"""
import numpy as np
import pandas as pd


def reliability_table(confidence: pd.Series, correct: pd.Series,
                      bin_count: int = 10) -> pd.DataFrame:
    """Aggregate mean confidence, accuracy and count per bin."""
    edges = np.linspace(0, 1, bin_count + 1)
    bins = pd.cut(confidence, edges, include_lowest=True)
    # observed=True drops the low bins: top confidence stays above 1/8
    return pd.DataFrame({
        "confidence": confidence, "correct": correct,
    }).groupby(bins, observed=True).agg(
        confidence=("confidence", "mean"),
        accuracy=("correct", "mean"),
        count=("correct", "size"))


def ece(confidence: pd.Series, correct: pd.Series,
        bin_count: int = 10) -> float:
    """Score expected calibration error over the reliability bins."""
    table = reliability_table(confidence, correct, bin_count)
    weights = table["count"] / table["count"].sum()
    gaps = (table["confidence"] - table["accuracy"]).abs()
    return float((weights * gaps).sum())
