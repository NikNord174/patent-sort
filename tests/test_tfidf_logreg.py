import pytest
import pandas as pd
from sklearn.pipeline import Pipeline

from src.models.tfidf_logreg import build

CONFIG = {"min_df": 1, "max_iter": 200}

ABSTRACTS = pd.Series([
    "A photovoltaic cell converts solar irradiance.",
    "The solar array feeds the inverter.",
    "Solar tracking raises the photovoltaic yield.",
    "The vehicle engine burns less fuel.",
    "An exhaust system for the vehicle engine.",
    "The hybrid vehicle recovers braking energy.",
])
LABELS = pd.Series(["Y02E"] * 3 + ["Y02T"] * 3)


def fitted(config: dict = CONFIG, arm: str = "plain") -> Pipeline:
    return build(config, arm).fit(ABSTRACTS, LABELS)


def test_learns_separable_toy_classes() -> None:
    held_out = pd.Series([
        "The photovoltaic module faces the solar noon.",
        "The engine mounts inside the vehicle.",
    ])
    assert list(fitted().predict(held_out)) == ["Y02E", "Y02T"]


def test_min_df_prunes_rare_terms() -> None:
    vocabulary = fitted(
        {**CONFIG, "min_df": 2}).named_steps["tfidf"].vocabulary_
    assert "solar" in vocabulary        # appears in three abstracts
    assert "inverter" not in vocabulary  # appears in one


def test_weights_arm_sets_the_class_weights() -> None:
    model = build(CONFIG, "weights")
    assert model.named_steps["logreg"].class_weight == "balanced"
    assert fitted(arm="plain").named_steps["logreg"].class_weight is None


def test_unknown_arm_raises() -> None:
    with pytest.raises(ValueError):
        build(CONFIG, "boosted")
