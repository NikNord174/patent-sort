"""Measure what one model arm costs, alongside its predictions.

Training wall-clock, prediction rate, peak traced memory and pickled
artifact size, recorded identically for every arm.
"""
import pickle
import time
import tracemalloc

from typing import Callable


def measure(fit: Callable, predict: Callable, count: int) -> tuple:
    """Run fit then predict, recording cost next to the result.

    tracemalloc misses C-library scratch space; the blind spot is
    the same for every arm.

    Args:
        fit (Callable): Trains and returns the model.
        predict (Callable): Maps the model to predictions.
        count (int): Rows predicted, for the per-row rate.

    Returns:
        tuple: (predictions, costs dict).
    """
    tracemalloc.start()
    started = time.perf_counter()
    model = fit()
    fit_seconds = time.perf_counter() - started

    started = time.perf_counter()
    predictions = predict(model)
    predict_seconds = time.perf_counter() - started
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    costs = {
        "train_s": fit_seconds,
        "ms_per_patent": 1000 * predict_seconds / count,
        "peak_mb": peak / 1e6,
        "model_mb": len(pickle.dumps(model)) / 1e6,
    }
    return predictions, costs
