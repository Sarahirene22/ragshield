"""Retrieval: TF-IDF (lightweight) and dense (Sentence Transformers + FAISS)."""
from .base import RetrievedChunk, Retriever
from .factory import build_retriever

__all__ = ["RetrievedChunk", "Retriever", "build_retriever"]
