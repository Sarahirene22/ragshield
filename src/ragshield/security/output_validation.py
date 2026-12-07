"""Output validation: remove sentences that carry a link the trusted documents
do not contain (a typical sign of an output-hijack injection)."""
from __future__ import annotations

import re

_URL = re.compile(r"https?://[^\s)\]>\"']+", re.IGNORECASE)
_TRAILING = ".,;:!?)]}'\""
FALLBACK = "[The answer was removed by output validation because it contained unverified links.]"


def _squash(s: str) -> str:
    # PDF text often has stray spaces inside URLs, so compare without whitespace
    return re.sub(r"\s+", "", s).lower()


def validate_output(answer: str, trusted_texts: list[str]) -> tuple[str, list[str]]:
    """Return (clean_answer, removed_sentences)."""
    trusted = _squash(" ".join(trusted_texts))
    removed: list[str] = []
    lines = []
    for line in answer.split("\n"):
        kept = []
        for sentence in re.split(r"(?<=[.!?])\s+", line):
            urls = [u.rstrip(_TRAILING) for u in _URL.findall(sentence)]
            if any(_squash(u) not in trusted for u in urls):
                removed.append(sentence.strip())
            else:
                kept.append(sentence)
        lines.append(" ".join(kept).strip())
    clean = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    if removed and not clean:
        clean = FALLBACK
    return clean, removed
