"""Build a retriever from the config and the SQLite store."""
from __future__ import annotations

from ragshield.ingest.store import Store

from .base import Retriever


def build_retriever(method: str, store: Store, cfg: dict) -> Retriever:
    chunks = store.get_chunks()
    if method == "tfidf":
        from .tfidf import TfidfRetriever
        return TfidfRetriever(chunks)
    if method == "dense":
        from .dense import DenseRetriever
        return DenseRetriever(chunks, cfg["retrieval"]["embedding_model"],
                              cache_dir=cfg["paths"]["processed_dir"])
    raise ValueError(f"Unknown retrieval method: {method!r} (use 'tfidf' or 'dense')")
