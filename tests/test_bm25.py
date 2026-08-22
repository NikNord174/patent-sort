import numpy as np
import pandas as pd

from src.models.bm25 import BM25Voter

ABSTRACTS = pd.Series([
    "solar cell converts the sunlight",
    "solar array tracks the sun",
    "solar inverter feeds the grid",
    "vehicle engine burns the fuel",
    "vehicle exhaust leaves the engine",
    "vehicle brakes recover the energy",
])
LABELS = pd.Series(["Y02E"] * 3 + ["Y02T"] * 3)


def fitted(neighbors: int = 3) -> BM25Voter:
    return BM25Voter(min_df=1, neighbors=neighbors).fit(
        ABSTRACTS, LABELS)


def test_neighbours_vote_the_obvious_class() -> None:
    queries = pd.Series(["the solar cell in the sun",
                         "the engine of the vehicle"])
    winners, shares = fitted().predict_share(queries)
    assert list(winners) == ["Y02E", "Y02T"]
    assert (shares == 1.0).all()


def test_share_is_the_winning_fraction() -> None:
    # Two solar terms against one engine doc in the top 3
    query = pd.Series(["solar panel beside the vehicle engine"])
    _, shares = fitted().predict_share(query)
    assert 0 < shares[0] <= 1
    assert shares[0] * 3 == int(shares[0] * 3)  # k-th of three votes


def test_common_terms_do_not_discriminate() -> None:
    # "the" appears in every document: the Lucene +1 keeps its weight
    # positive, but a pure-stopword query must score every document
    # the same and far below a contentful one
    model = fitted()
    stopword = model.vectorizer.transform(pd.Series(["the the the"]))
    scores = (stopword @ model.weights).toarray()
    assert np.ptp(scores) < 1e-6
    contentful = model.vectorizer.transform(pd.Series(["solar cell"]))
    assert (contentful @ model.weights).toarray().max() > scores.max()


def test_predict_matches_predict_share() -> None:
    queries = pd.Series(["solar sunlight", "vehicle fuel"])
    model = fitted()
    assert list(model.predict(queries)) == list(
        model.predict_share(queries)[0])


def test_batching_is_invisible(monkeypatch) -> None:
    import src.models.bm25 as bm25
    queries = pd.Series(["solar cell"] * 5)
    whole = fitted().predict(queries)
    monkeypatch.setattr(bm25, "BATCH", 2)
    batched = fitted().predict(queries)
    assert list(whole) == list(batched)
    assert isinstance(whole, np.ndarray)
