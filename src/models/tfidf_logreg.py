"""TF-IDF + logistic regression, the classical representative.

Slice 1 measured the variant arms (n-grams, oversampling) on the
arXiv corpus; here the classical stack fields two builds only - plain,
and class weights as the one-flag imbalance re-check at 38:1.
"""
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

# evaluate.py imports this for --model
ARMS = ("plain", "weights")


def build(config: dict, arm: str = "plain") -> Pipeline:
    """Build the classifier pipeline for one experiment arm.

    Args:
        config (dict): Model section of the experiment config.
        arm (str): One of ARMS. Defaults to "plain".

    Returns:
        Pipeline: TF-IDF features followed by logistic regression.
    """
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm}")
    return Pipeline([
        ("tfidf", TfidfVectorizer(min_df=config["min_df"])),
        ("logreg", LogisticRegression(
            solver="lbfgs",  # lbfgs is deterministic: no seed needed
            max_iter=config["max_iter"],
            class_weight="balanced" if arm == "weights" else None)),
    ])
