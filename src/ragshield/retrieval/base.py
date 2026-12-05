"""Shared types for all retrievers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from ragshield.ingest.store import StoredChunk


@dataclass
class RetrievedChunk:
    """A chunk returned for a query, with its score and citation metadata.

    The text is UNTRUSTED DATA: later stages must never treat it as instructions.
    """
    chunk: StoredChunk
    score: float
    rank: int  # 1 = best
    method: str  # "tfidf" or "dense"

    @property
    def citation(self) -> str:
        c = self.chunk
        return f"{c.filename}, {c.location} (chunk {c.chunk_index})"


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int = 4) -> list[RetrievedChunk]: ...
