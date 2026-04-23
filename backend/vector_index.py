from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer


@dataclass(frozen=True)
class SearchHit:
    index: int
    score: float


class LocalVectorIndex:
    """Free local vector-search baseline using scikit-learn.

    The index creates sparse TF-IDF features, projects them into a dense latent
    semantic space with SVD, normalizes vectors, then performs cosine nearest
    neighbor search. It is intentionally dependency-light so the project stays
    offline and zero-cost.
    """

    def __init__(self, documents: Sequence[str], max_dimensions: int = 64):
        if not documents:
            raise ValueError("At least one document is required.")

        self.documents = list(documents)
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
            norm="l2",
        )
        self.sparse_matrix = self.vectorizer.fit_transform(self.documents)
        max_components = min(
            max_dimensions,
            self.sparse_matrix.shape[0] - 1,
            self.sparse_matrix.shape[1] - 1,
        )

        if max_components >= 2:
            self.mode = "local-lsa-vector"
            self.encoder = make_pipeline(
                TruncatedSVD(n_components=max_components, random_state=42),
                Normalizer(copy=False),
            )
            self.matrix = self.encoder.fit_transform(self.sparse_matrix)
        else:
            self.mode = "local-tfidf-vector"
            self.encoder = None
            self.matrix = self.sparse_matrix

        self.neighbors = NearestNeighbors(metric="cosine", algorithm="brute")
        self.neighbors.fit(self.matrix)

    def encode_query(self, query: str):
        sparse_query = self.vectorizer.transform([query])
        if self.encoder is None:
            return sparse_query
        return self.encoder.transform(sparse_query)

    def search(self, query: str, top_k: int = 3) -> list[SearchHit]:
        count = min(max(1, top_k), len(self.documents))
        sparse_query = self.vectorizer.transform([query])
        query_vector = self.encoder.transform(sparse_query) if self.encoder else sparse_query
        distances, indexes = self.neighbors.kneighbors(
            query_vector, n_neighbors=len(self.documents)
        )
        lexical_scores = cosine_similarity(sparse_query, self.sparse_matrix).ravel()
        dense_scores = {int(index): max(0.0, 1.0 - float(distance)) for distance, index in zip(distances[0], indexes[0])}
        hits: list[SearchHit] = []
        for index in range(len(self.documents)):
            score = (0.65 * float(lexical_scores[index])) + (0.35 * dense_scores.get(index, 0.0))
            hits.append(SearchHit(index=index, score=round(score, 4)))
        return sorted(hits, key=lambda hit: hit.score, reverse=True)[:count]
