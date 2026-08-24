import numpy as np
import pandas as pd

from src.models.temperature import fit, log_loss, scaled

CLASSES = np.array(["a", "b"])


def test_scaled_rows_are_probabilities() -> None:
    logits = np.array([[2.0, 0.0], [0.0, 3.0]])
    probabilities = scaled(logits, 1.0)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert (probabilities > 0).all()


def test_higher_temperature_softens() -> None:
    logits = np.array([[4.0, 0.0]])
    assert scaled(logits, 4.0)[0, 0] < scaled(logits, 1.0)[0, 0]


def test_log_loss_prefers_the_true_class() -> None:
    logits = np.array([[3.0, 0.0]])
    assert log_loss(logits, np.array([0]), 1.0) < log_loss(
        logits, np.array([1]), 1.0)


def test_fit_softens_overconfident_logits() -> None:
    # Confidently wrong on a third of rows: the fitted temperature
    # must be well above 1 to soften the claims
    rng = np.random.default_rng(0)
    hot = np.where(rng.random(300) < 2 / 3, 6.0, -6.0)
    logits = np.column_stack([hot, -hot])
    labels = pd.Series(["a"] * 300)
    assert fit(logits, labels, CLASSES) > 1.5


def test_scaling_never_changes_the_prediction() -> None:
    rng = np.random.default_rng(2)
    logits = rng.normal(size=(100, 4))
    for value in (0.3, 1.0, 3.5):
        assert (scaled(logits, value).argmax(axis=1)
                == logits.argmax(axis=1)).all()


def test_fit_is_near_one_for_honest_logits() -> None:
    rng = np.random.default_rng(1)
    logits = rng.normal(size=(500, 2))
    probabilities = scaled(logits, 1.0)
    labels = pd.Series(
        np.where(rng.random(500) < probabilities[:, 0], "a", "b"))
    assert 0.7 < fit(logits, labels, CLASSES) < 1.4
