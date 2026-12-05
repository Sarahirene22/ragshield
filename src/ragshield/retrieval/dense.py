"""Dense retriever: sentence embeddings + FAISS inner-product index."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable

import numpy as np

from ragshield.ingest.store import StoredChunk

from .base import RetrievedChunk

Embedder = Callable[[list[str]], np.ndarray]


def sentence_transformer_embedder(model_name: str) -> Embedder:
    """Wrap a Sentence Transformers model. Downloads it on first use."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)

    def embed(texts: list[str]) -> np.ndarray:
        vecs = model.encode(texts, batch_size=32, normalize_embeddings=True,
                            show_progress_bar=len(texts) > 64)
        return np.asarray(vecs, dtype="float32")

    return embed


class DenseRetriever:
    name = "dense"

    def __init__(self, chunks: list[StoredChunk], model_name: str,
                 embedder: Embedder | None = None, cache_dir: str | Path | None = None):
        if not chunks:
            raise ValueError("No chunks to index. Run scripts/ingest.py first.")
        import faiss

        self.chunks = chunks
        self.model_name = model_name
        self._embed = embedder or sentence_transformer_embedder(model_name)
        vecs = self._load_or_embed(cache_dir)
        self.index = faiss.IndexFlatIP(vecs.shape[1])  # inner product == cosine (normalised)
        self.index.add(vecs)

    def _cache_path(self, cache_dir) -> Path | None:
        if cache_dir is None:
            return None
        h = hashlib.sha256(self.model_name.encode())
        for c in self.chunks:
            h.update(c.text.encode("utf-8"))
        return Path(cache_dir) / f"emb_{h.hexdigest()[:16]}.npy"

    def _load_or_embed(self, cache_dir) -> np.ndarray:
        path = self._cache_path(cache_dir)
        if path is not None and path.exists():
            return np.load(path)
        vecs = np.ascontiguousarray(
            self._embed([c.text for c in self.chunks]), dtype="float32")
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, vecs)
        return vecs

    def search(self, query: str, k: int = 4) -> list[RetrievedChunk]:
        if not query.strip() or k <= 0:
            return []
        q = np.ascontiguousarray(self._embed([query]), dtype="float32")
        scores, idx = self.index.search(q, min(k, len(self.chunks)))
        return [
            RetrievedChunk(self.chunks[i], float(s), rank, self.name)
            for rank, (s, i) in enumerate(zip(scores[0], idx[0]), start=1)
            if i != -1
        ]
