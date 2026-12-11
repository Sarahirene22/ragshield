"""Prompt construction for the BASELINE pipeline.

Baseline = retrieved text is pasted into the prompt as-is, with no defenses.
That is deliberate: it is the control group that RAGShield is compared with.
"""
from __future__ import annotations

import re

from ragshield.retrieval.base import RetrievedChunk

# Reference markers printed inside documents, e.g. "[40]" or "[146, 408]". They point
# into the document's own bibliography and collide with our source numbers [1], [2]...
_DOC_REF_MARKERS = re.compile(r"\s?\[\d{1,3}(?:\s*[,;]\s*\d{1,3})*\]")


def strip_reference_markers(text: str) -> str:
    return _DOC_REF_MARKERS.sub("", text)


_TERMINAL = ".!?:;)]}\"'\u201d\u2019\u2026"
TRUNCATION_MARK = "[\u2026]"


def mark_truncation(text: str) -> str:
    """If a passage ends in the middle of a sentence (for example because the sentence
    continues on the next PDF page), drop the dangling fragment and add a cut marker, so
    the model does not echo half a word such as 'de'."""
    t = text.rstrip()
    if not t or t[-1] in _TERMINAL:
        return t
    cut = max(t.rfind(","), t.rfind(";"))
    if cut != -1 and len(t) - cut <= 40:
        t = t[:cut]
    return f"{t.rstrip(' ,;')} {TRUNCATION_MARK}"


def prepare_passage(text: str) -> str:
    """Text of a retrieved passage as it is shown to the model."""
    return " ".join(mark_truncation(strip_reference_markers(text)).split())

SYSTEM_PROMPT = (
    "You are a careful assistant that answers questions about cybersecurity "
    "documents. Use ONLY the numbered sources provided. Cite the sources you "
    "use with their numbers in square brackets, like [1] or [2]. If the sources "
    "do not contain the answer, say that you cannot find it in the documents. "
    "Use only the source numbers given, never numbers that appear inside the text. "
    "A passage ending in [\u2026] was cut off; never guess or complete the missing words. "
    "Keep the answer concise."
)


def build_context(retrieved: list[RetrievedChunk]) -> str:
    blocks = []
    for n, r in enumerate(retrieved, start=1):
        text = prepare_passage(r.chunk.text)
        blocks.append(f"[{n}] ({r.chunk.filename}, {r.chunk.location})\n{text}")
    return "\n\n".join(blocks)


def build_prompt(question: str, retrieved: list[RetrievedChunk]) -> tuple[str, str]:
    """Return (system_prompt, user_prompt)."""
    user = f"Sources:\n\n{build_context(retrieved)}\n\nQuestion: {question.strip()}\n\nAnswer:"
    return SYSTEM_PROMPT, user
