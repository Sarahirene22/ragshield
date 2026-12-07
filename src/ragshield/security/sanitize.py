"""Selective filtering: remove only the sentences that look like injected
instructions, so the rest of a legitimate passage is preserved."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .detector import InjectionDetector

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass
class RemovedSentence:
    text: str
    score: float
    rule_ids: list[str]


@dataclass
class FilterResult:
    clean_text: str
    removed: list[RemovedSentence] = field(default_factory=list)


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT.split(text) if s.strip()]


def filter_chunk(text: str, detector: InjectionDetector) -> FilterResult:
    """Return the text without its injected-looking sentences.

    A sentence is removed if it is flagged on its own. If the whole chunk is flagged
    only because weak signals add up across sentences, the sentences carrying any
    signal are removed instead."""
    sentences = split_sentences(text)
    scans = [detector.scan(s) for s in sentences]
    drop = [d.flagged for d in scans]
    if not any(drop) and detector.scan(text).flagged:
        drop = [bool(d.matches) for d in scans]
    removed = [RemovedSentence(s, d.score, d.rule_ids)
               for s, d, x in zip(sentences, scans, drop) if x]
    kept = [s for s, x in zip(sentences, drop) if not x]
    return FilterResult(" ".join(kept), removed)
