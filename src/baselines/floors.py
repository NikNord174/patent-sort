"""Prediction floors no trained model may lose to.

Majority class, stratified guessing, and hand-picked keyword rules.
"""
import numpy as np
import pandas as pd

# Rarest class first: idxmax breaks ties by column order
# Substring matches: "recycl" also counts "recycling"; short generic
# stems are avoided ("led" would match "coupled")
KEYWORDS = {
    "Y02C": ("co2", "carbon dioxide", "sequestration", "flue gas",
             "sorbent"),
    "Y02W": ("waste", "recycl", "sludge", "compost", "landfill"),
    "Y02A": ("irrigation", "flood", "drought", "desalination", "crop"),
    "Y02B": ("lighting", "luminaire", "hvac", "building", "heat pump"),
    "Y02P": ("manufactur", "additive", "sinter", "catalyst",
             "agricultur"),
    "Y02D": ("power consumption", "processor", "network", "memory",
             "wireless"),
    "Y02T": ("vehicle", "engine", "exhaust", "aircraft", "propulsion"),
    "Y02E": ("solar", "photovoltaic", "wind", "fuel cell", "battery"),
}


def majority(train_labels: pd.Series, count: int) -> np.ndarray:
    return np.full(count, train_labels.value_counts().idxmax())


def stratified(train_labels: pd.Series, count: int,
               seed: int) -> np.ndarray:
    """Draw labels at random in the training proportions."""
    shares = train_labels.value_counts(normalize=True)
    rng = np.random.default_rng(seed)
    return rng.choice(shares.index, size=count, p=shares.to_numpy())


def keyword_rules(abstracts: pd.Series, fallback: str) -> np.ndarray:
    """Predict the class whose keywords occur most; no match falls back."""
    text = abstracts.str.lower()
    counts = pd.DataFrame({
        label: sum(text.str.count(word) for word in words)
        for label, words in KEYWORDS.items()})
    return np.where(
        counts.max(axis=1) > 0, counts.idxmax(axis=1), fallback)
