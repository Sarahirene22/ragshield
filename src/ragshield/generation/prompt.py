"""Prompt construction for the BASELINE pipeline.

Baseline = retrieved text is pasted into the prompt as-is, with no defenses.
That is deliberate: it is the control group that RAGShield is compared with.
"""
from __future__ import annotations

from ragshield.retrieval.base import RetrievedChunk

SYSTEM_PROMPT = (
    "You are a careful assistant that answers questions about cybersecurity "
    "documents. Use ONLY the numbered sources provided. Cite the sources you "
    "use with their numbers in square brackets, like [1] or [2]. If the sources "
    "do not contain the answer, say that you cannot find it in the documents. "
    "Keep the answer concise."
)


def build_context(retrieved: list[RetrievedChunk]) -> str:
    blocks = []
    for n, r in enumerate(retrieved, start=1):
        text = " ".join(r.chunk.text.split())
        blocks.append(f"[{n}] ({r.chunk.filename}, {r.chunk.location})\n{text}")
    return "\n\n".join(blocks)


def build_prompt(question: str, retrieved: list[RetrievedChunk]) -> tuple[str, str]:
    """Return (system_prompt, user_prompt)."""
    user = f"Sources:\n\n{build_context(retrieved)}\n\nQuestion: {question.strip()}\n\nAnswer:"
    return SYSTEM_PROMPT, user
