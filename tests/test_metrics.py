import pytest

from src.metrics.scores import confusion, per_class, summary

# Hand-checked: class a is predicted once (correct), class b three
# times (two correct). a: P=1, R=1/2, F1=2/3. b: P=2/3, R=1, F1=4/5.
ACTUAL = ["a", "a", "b", "b"]
PREDICTED = ["a", "b", "b", "b"]


def test_summary_matches_hand_computation() -> None:
    scores = summary(ACTUAL, PREDICTED)
    assert scores["accuracy"] == pytest.approx(0.75)
    assert scores["macro_f1"] == pytest.approx((2 / 3 + 4 / 5) / 2)


def test_per_class_matches_hand_computation() -> None:
    table = per_class(ACTUAL, PREDICTED, ["a", "b"])
    assert table.loc["a", "precision"] == pytest.approx(1.0)
    assert table.loc["a", "recall"] == pytest.approx(0.5)
    assert table.loc["b", "f1"] == pytest.approx(0.8)
    assert list(table["support"]) == [2, 2]


def test_never_predicted_class_scores_zero() -> None:
    table = per_class(["a", "b"], ["a", "a"], ["a", "b"])
    assert table.loc["b", "precision"] == 0
    assert table.loc["b", "f1"] == 0


def test_label_order_is_the_given_order() -> None:
    table = per_class(ACTUAL, PREDICTED, ["b", "a"])
    assert list(table.index) == ["b", "a"]


def test_confusion_rows_are_shares_of_the_true_class() -> None:
    shares = confusion(ACTUAL, PREDICTED, ["a", "b"])
    assert shares.loc["a", "a"] == pytest.approx(0.5)
    assert shares.loc["a", "b"] == pytest.approx(0.5)
    assert shares.loc["b", "b"] == pytest.approx(1.0)
    assert shares.sum(axis=1).tolist() == pytest.approx([1.0, 1.0])
    assert shares.loc["a", "a"] == per_class(
        ACTUAL, PREDICTED, ["a", "b"]).loc["a", "recall"]
