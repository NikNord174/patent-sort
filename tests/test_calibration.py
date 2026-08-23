import pandas as pd

from src.metrics.calibration import ece, reliability_table


def test_honest_confidence_scores_zero() -> None:
    confidence = pd.Series([0.75] * 4)
    correct = pd.Series([True, True, True, False])
    assert ece(confidence, correct) == 0.0


def test_overconfidence_is_the_gap() -> None:
    confidence = pd.Series([0.95] * 4)
    correct = pd.Series([True, False, False, False])
    assert abs(ece(confidence, correct) - 0.7) < 1e-9


def test_bins_weigh_by_count() -> None:
    confidence = pd.Series([0.95, 0.95, 0.95, 0.55])
    correct = pd.Series([True, True, True, False])
    # 0.75 * |0.95 - 1| + 0.25 * |0.55 - 0| = 0.175
    assert abs(ece(confidence, correct) - 0.175) < 1e-9


def test_reliability_table_drops_empty_bins() -> None:
    confidence = pd.Series([0.05, 0.95])
    correct = pd.Series([False, True])
    table = reliability_table(confidence, correct)
    assert len(table) == 2
    assert list(table.columns) == ["confidence", "accuracy", "count"]
