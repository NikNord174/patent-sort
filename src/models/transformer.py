"""DistilBERT with an eight-way head, the transformer arm.

The pretrained trunk gets a fresh classification layer and the whole
network fine-tunes for a few epochs at a gentle learning rate, on
the Mac GPU (MPS) when reachable.
"""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification, AutoTokenizer)

from src.models.temperature import scaled


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def subsampled(texts: pd.Series, labels: pd.Series, size: int,
               seed: int) -> tuple[pd.Series, pd.Series]:
    """Seeded joint subsample; size 0 (or oversize) keeps everything.

    Plain random, not stratified: the imbalance is part of the task
    and stays realistic at every size.
    """
    if not size or size >= len(texts):
        return texts, labels
    keep = texts.sample(size, random_state=seed).index
    return texts.loc[keep], labels.loc[keep]


class TransformerClassifier:
    """Fine-tuned sequence classifier over the config's model."""

    def __init__(self, config: dict, classes: list[str],
                 model_factory=None) -> None:
        self.config = config
        self.classes = np.array(classes)
        self.tokenizer = AutoTokenizer.from_pretrained(
            config["model_name"])
        # None (not a lambda): the fitted object must stay picklable
        # for the cost meter's artifact-size measurement
        self.factory = model_factory
        self.device = pick_device()

    def _pretrained(self):
        return AutoModelForSequenceClassification.from_pretrained(
            self.config["model_name"], num_labels=len(self.classes))

    def _encoded(self, texts: tuple) -> tuple:
        # Per-batch dynamic padding: memory stays batch-sized (the
        # 100k run died of memory when everything was tokenized up
        # front) and short batches skip the padding compute
        batch = self.tokenizer(
            list(texts), truncation=True, padding=True,
            max_length=self.config["max_length"], return_tensors="pt")
        return batch["input_ids"], batch["attention_mask"]

    def _train_batch(self, rows: list) -> tuple:
        texts, labels = zip(*rows)
        ids, mask = self._encoded(texts)
        return ids, mask, torch.tensor(labels)

    def fit(self, texts: pd.Series,
            labels: pd.Series) -> "TransformerClassifier":
        config = self.config
        texts, labels = subsampled(
            texts, labels, config["train_subsample"], config["seed"])
        torch.manual_seed(config["seed"])
        factory = self.factory or self._pretrained
        model = factory().to(self.device).train()
        truth = pd.Index(self.classes).get_indexer(labels)
        loader = DataLoader(
            list(zip(texts.tolist(), truth.tolist())),
            batch_size=config["batch_size"], shuffle=True,
            generator=torch.Generator().manual_seed(config["seed"]),
            collate_fn=self._train_batch)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=config["learning_rate"])
        for _ in range(config["epochs"]):
            for batch_ids, batch_mask, batch_truth in loader:
                loss = model(
                    input_ids=batch_ids.to(self.device),
                    attention_mask=batch_mask.to(self.device),
                    labels=batch_truth.to(self.device)).loss
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
        self.model = model.eval()
        return self

    def save(self, path) -> None:
        """Write the fitted weights; the config stays the recipe."""
        torch.save(self.model.state_dict(), path)

    def load(self, path) -> "TransformerClassifier":
        """Rebuild the model from saved weights, skipping the fit."""
        factory = self.factory or self._pretrained
        model = factory()
        model.load_state_dict(
            torch.load(path, map_location="cpu"))
        self.model = model.to(self.device).eval()
        return self

    def predict_logits(self, texts: pd.Series) -> np.ndarray:
        loader = DataLoader(texts.tolist(),
                            batch_size=self.config["batch_size"],
                            collate_fn=self._encoded)
        rows = []
        with torch.no_grad():
            for batch_ids, batch_mask in loader:
                logits = self.model(
                    input_ids=batch_ids.to(self.device),
                    attention_mask=batch_mask.to(self.device)).logits
                rows.append(logits.cpu().numpy())
        return np.concatenate(rows)

    def predict_proba(self, texts: pd.Series) -> np.ndarray:
        # Softmax at temperature 1: the scaling machinery is shared
        # with the calibration step
        return scaled(self.predict_logits(texts), 1.0)

    def predict(self, texts: pd.Series) -> np.ndarray:
        return self.classes[self.predict_logits(texts).argmax(axis=1)]
