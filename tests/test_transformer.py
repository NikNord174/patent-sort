from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.models.transformer import (
    TransformerClassifier, pick_device, subsampled)

CLASSES = ["Y02E", "Y02T"]
CONFIG = {"model_name": "distilbert-base-uncased", "max_length": 16,
          "batch_size": 4, "learning_rate": 1e-3, "epochs": 1,
          "train_subsample": 0, "seed": 0}

TEXTS = pd.Series(["solar cell panel", "solar array sun",
                   "vehicle engine fuel", "vehicle exhaust engine"] * 4)
LABELS = pd.Series(["Y02E", "Y02E", "Y02T", "Y02T"] * 4)


def tokenizer_cached() -> bool:
    cache = Path.home() / ".cache" / "huggingface"
    return any(cache.glob("**/models--distilbert-base-uncased/**"))


def tiny_model():
    from transformers import (
        DistilBertConfig, DistilBertForSequenceClassification)
    return DistilBertForSequenceClassification(DistilBertConfig(
        dim=32, n_layers=1, n_heads=2, hidden_dim=64,
        num_labels=len(CLASSES)))


def test_pick_device_returns_a_device() -> None:
    assert isinstance(pick_device(), torch.device)


def test_subsampled_keeps_everything_at_zero() -> None:
    texts, labels = subsampled(TEXTS, LABELS, 0, seed=0)
    assert len(texts) == len(TEXTS)


def test_subsampled_is_joint_and_seeded() -> None:
    texts, labels = subsampled(TEXTS, LABELS, 6, seed=0)
    again, _ = subsampled(TEXTS, LABELS, 6, seed=0)
    assert len(texts) == 6
    assert texts.index.equals(again.index)
    assert (LABELS.loc[texts.index] == labels).all()


@pytest.mark.skipif(not tokenizer_cached(),
                    reason="tokenizer not in the local cache")
def test_checkpoint_round_trip(tmp_path) -> None:
    fitted = TransformerClassifier(
        CONFIG, CLASSES, model_factory=tiny_model)
    fitted.fit(TEXTS, LABELS)
    path = tmp_path / "weights.pt"
    fitted.save(path)
    loaded = TransformerClassifier(
        CONFIG, CLASSES, model_factory=tiny_model).load(path)
    assert np.allclose(fitted.predict_logits(TEXTS),
                       loaded.predict_logits(TEXTS), atol=1e-4)


@pytest.mark.skipif(not tokenizer_cached(),
                    reason="tokenizer not in the local cache")
def test_fit_and_predict_end_to_end() -> None:
    # A tiny random-weight model exercises the full loop offline
    model = TransformerClassifier(
        CONFIG, CLASSES, model_factory=tiny_model)
    model.fit(TEXTS, LABELS)
    predictions = model.predict(TEXTS)
    assert set(predictions) <= set(CLASSES)
    probabilities = model.predict_proba(TEXTS)
    assert probabilities.shape == (len(TEXTS), len(CLASSES))
    assert np.allclose(probabilities.sum(axis=1), 1.0)
