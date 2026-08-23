"""Fit and apply temperature scaling to classifier logits."""
import numpy as np
import pandas as pd

GRID = 33
BRACKET = (0.25, 4.0)
ROUNDS = 3


def scaled(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Convert logits to probabilities at the given temperature."""
    shifted = logits / temperature
    shifted = shifted - shifted.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def log_loss(logits: np.ndarray, truth: np.ndarray, temperature: float) \
        -> float:
    """Compute the mean negative log-probability of the true class."""
    probabilities = scaled(logits, temperature)
    return float(-np.log(
        probabilities[np.arange(len(truth)), truth]).mean())


def fit(logits: np.ndarray, labels: pd.Series,
        classes: np.ndarray) -> float:
    """Fit the temperature minimizing log-loss on the given rows.

    Args:
        logits (np.ndarray): Raw class scores, one row per sample.
        labels (pd.Series): True labels for the same rows.
        classes (np.ndarray): Class order matching the logit columns.

    Returns:
        float: The fitted temperature.
    """
    truth = pd.Index(classes).get_indexer(labels)
    low, high = BRACKET
    # The loss is 1-D and smooth: grid refinement, no optimizer needed
    for _ in range(ROUNDS):
        grid = np.geomspace(low, high, GRID)
        losses = [log_loss(logits, truth, t) for t in grid]
        best = int(np.argmin(losses))
        low = grid[max(best - 1, 0)]
        high = grid[min(best + 1, GRID - 1)]
    return float(grid[best])
