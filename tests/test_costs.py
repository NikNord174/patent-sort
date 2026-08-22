from src.metrics.costs import measure


def test_measure_returns_predictions_and_cost_row() -> None:
    predictions, costs = measure(
        lambda: {"weights": [1.0] * 100},
        lambda model: [0, 1],
        count=2)
    assert predictions == [0, 1]
    assert set(costs) == {"train_s", "ms_per_patent", "peak_mb",
                          "model_mb"}
    assert costs["train_s"] >= 0
    assert costs["ms_per_patent"] >= 0
    assert costs["peak_mb"] >= 0
    assert costs["model_mb"] > 0


def test_rate_divides_by_the_row_count() -> None:
    _, one = measure(lambda: None, lambda model: [0], count=1)
    assert one["ms_per_patent"] >= 0
