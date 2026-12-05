"""Heuristic filter for chunks that carry no answerable content.

Dropped: table-of-contents lines (dot leaders), bibliography/reference lists,
and chunks that are mostly symbols/numbers. The caller reports how many were
dropped, so nothing is discarded silently.
"""
from __future__ import annotations

import re

_DOT_LEADERS = re.compile(r"(?:\.\s?){5,}")
_CITATION_MARKS = re.compile(r"\[\d{1,3}\]")
_REF_MARKERS = re.compile(r"(?:URL:|doi:|arxiv\.org|https?://)", re.IGNORECASE)


def low_quality_reason(text: str) -> str | None:
    """Return a short reason if the chunk is noise, else None."""
    stripped = text.strip()
    if not stripped:
        return "empty"
    # table of contents: lots of dot leaders
    leader_chars = sum(len(m.group(0)) for m in _DOT_LEADERS.finditer(stripped))
    if leader_chars / len(stripped) > 0.25:
        return "table of contents"
    # bibliography: several "[123]" entries together with URLs/DOIs
    refs = len(_REF_MARKERS.findall(stripped))
    cites = len(_CITATION_MARKS.findall(stripped))
    if refs >= 2 and cites >= 1:
        return "reference list"
    if refs >= 3:
        return "reference list"
    # mostly non-letters
    letters = sum(ch.isalpha() for ch in stripped)
    if len(stripped) >= 40 and letters / len(stripped) < 0.5:
        return "mostly symbols/numbers"
    return None
