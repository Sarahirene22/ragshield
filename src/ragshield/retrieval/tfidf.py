"""TF-IDF retriever: fast, needs no model download, good fallback."""
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer

from ragshield.ingest.store import StoredChunk

from .base import RetrievedChunk


class TfidfRetriever:
    name = "tfidf"

    def __init__(self, chunks: list[StoredChunk]):
        if not chunks:
            raise ValueError("No chunks to index. Run scripts/ingest.py first.")
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(
            lowercase=True, stop_words="english", ngram_range=(1, 2), sublinear_tf=True
        )
        # rows are L2-normalised, so a dot product equals cosine similarity
        self.matrix = self.vectorizer.fit_transform(c.text for c in chunks)

    def search(self, query: str, k: int = 4) -> list[RetrievedChunk]:
        if not query.strip() or k <= 0:
            return []
        q = self.vectorizer.transform([query])
        scores = (self.matrix @ q.T).toarray().ravel()
        order = scores.argsort()[::-1][:k]
        results = []
        for i in order:
            if scores[i] <= 0:
                break  # no word overlap: not a real match
            results.append(RetrievedChunk(self.chunks[i], float(scores[i]),
                                          len(results) + 1, self.name))
        return results
