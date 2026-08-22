"""BM25 nearest-neighbour voting over the training corpus.

Each query abstract retrieves its k highest-BM25 training patents;
they vote, and the winning share doubles as the confidence. The
scorer is vectorized: document weights are precomputed once into a
sparse matrix, and queries score against every document in one
sparse product per batch - a per-document Python loop would take
hours at this corpus size.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sparse
from sklearn.feature_extraction.text import CountVectorizer

K1 = 1.5   # term-frequency saturation, the textbook default
B = 0.75   # length normalization, the textbook default
BATCH = 128


class BM25Voter:
    """k-nearest-neighbour classifier under BM25 similarity."""

    def __init__(self, min_df: int, neighbors: int) -> None:
        self.neighbors = neighbors
        self.vectorizer = CountVectorizer(min_df=min_df)

    def fit(self, texts: pd.Series, labels: pd.Series) -> "BM25Voter":
        """Precompute the per-document BM25 term weights."""
        counts = self.vectorizer.fit_transform(texts).tocoo()
        documents, _ = counts.shape
        frequency = np.bincount(
            counts.col, minlength=counts.shape[1])
        # The +1 keeps weights positive for terms in over half the
        # corpus, as in Lucene
        idf = np.log(1 + (documents - frequency + 0.5)
                     / (frequency + 0.5))
        lengths = np.asarray(counts.sum(axis=1)).ravel()
        saturation = counts.data * (K1 + 1) / (
            counts.data
            + K1 * (1 - B + B * lengths[counts.row] / lengths.mean()))
        self.weights = sparse.csr_matrix(
            (saturation * idf[counts.col], (counts.row, counts.col)),
            shape=counts.shape, dtype=np.float32).T.tocsr()
        self.labels = labels.to_numpy()
        return self

    def _vote(self, scores: np.ndarray) -> tuple[list, list]:
        top = np.argpartition(
            scores, -self.neighbors, axis=1)[:, -self.neighbors:]
        winners, shares = [], []
        for row in self.labels[top]:
            values, counts = np.unique(row, return_counts=True)
            best = counts.argmax()  # tie breaks alphabetically
            winners.append(values[best])
            shares.append(counts[best] / self.neighbors)
        return winners, shares

    def predict_share(self, texts: pd.Series) -> tuple[np.ndarray,
                                                       np.ndarray]:
        """Predict labels and the winning vote share per query."""
        queries = self.vectorizer.transform(texts)
        winners, shares = [], []
        for start in range(0, queries.shape[0], BATCH):
            batch = queries[start:start + BATCH]
            scores = (batch @ self.weights).toarray()
            labels, share = self._vote(scores)
            winners.extend(labels)
            shares.extend(share)
        return np.array(winners), np.array(shares)

    def predict(self, texts: pd.Series) -> np.ndarray:
        return self.predict_share(texts)[0]
