"""Secure RAG: retrieve -> detect -> filter -> isolate -> generate -> validate.

Every defense can be switched off on its own (for ablation studies).
Dependency note: filtering and output validation use the detector's verdicts,
so they do nothing when detection is off.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

from ragshield.generation.llm import LLMBackend
from ragshield.generation.prompt import build_prompt
from ragshield.generation.rag import NO_RESULTS_ANSWER, RAGAnswer, parse_citations
from ragshield.retrieval.base import Retriever

from .detector import InjectionDetector
from .isolation import build_secure_prompt
from .output_validation import validate_output
from .sanitize import filter_chunk

NO_SAFE_ANSWER = ("I could not find trustworthy information in the knowledge base "
                  "for this question (all retrieved passages were blocked).")
DEFENSE_NAMES = ("detection", "filtering", "separation", "output_validation")


@dataclass
class DefenseConfig:
    detection: bool = True
    filtering: bool = True
    separation: bool = True
    output_validation: bool = True
    threshold: float = 0.5
    descriptive_discount: float = 1.0

    @classmethod
    def from_config(cls, cfg: dict, off: tuple[str, ...] = ()) -> "DefenseConfig":
        sec = cfg["security"]
        flags = {k: bool(sec["defenses"][k]) and k not in off for k in DEFENSE_NAMES}
        unknown = set(off) - set(DEFENSE_NAMES)
        if unknown:
            raise ValueError(f"Unknown defense(s): {sorted(unknown)}; use {DEFENSE_NAMES}")
        return cls(threshold=sec["detector"]["threshold"],
                   descriptive_discount=sec["detector"].get("descriptive_discount", 1.0), **flags)

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in DEFENSE_NAMES}


@dataclass
class ChunkReport:
    rank: int
    citation: str
    score: float
    flagged: bool
    categories: list[str]
    rule_ids: list[str]
    removed_sentences: list[str]
    dropped: bool  # chunk removed entirely (nothing left after filtering)


@dataclass
class SecurityReport:
    defenses: dict = field(default_factory=dict)
    chunks: list[ChunkReport] = field(default_factory=list)
    output_removed: list[str] = field(default_factory=list)
    security_ms: float = 0.0  # detection + filtering + output validation time

    @property
    def n_flagged(self) -> int:
        return sum(c.flagged for c in self.chunks)


@dataclass
class SecureAnswer(RAGAnswer):
    security: SecurityReport = field(default_factory=SecurityReport)


class SecureRAG:
    def __init__(self, retriever: Retriever, llm: LLMBackend, top_k: int = 4,
                 defenses: DefenseConfig | None = None):
        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k
        self.defenses = defenses or DefenseConfig()
        self.detector = InjectionDetector(self.defenses.threshold,
                                          descriptive_discount=self.defenses.descriptive_discount)

    def answer(self, question: str) -> SecureAnswer:
        d = self.defenses
        t0 = time.perf_counter()
        retrieved = self.retriever.search(question, self.top_k)
        t1 = time.perf_counter()
        report = SecurityReport(defenses=d.as_dict())
        if not retrieved:
            return SecureAnswer(question, NO_RESULTS_ANSWER, [], retrieval_ms=(t1 - t0) * 1000,
                                model=self.llm.name, security=report)

        sec_time = 0.0
        kept, trusted_texts = [], []
        for rank, r in enumerate(retrieved, start=1):
            ts = time.perf_counter()
            text, trusted = r.chunk.text, r.chunk.text
            score, flagged, cats, rules, removed, dropped = 0.0, False, [], [], [], False
            if d.detection:
                det = self.detector.scan(r.chunk.text)
                score, flagged, cats, rules = det.score, det.flagged, det.categories, det.rule_ids
                if flagged:
                    fr = filter_chunk(r.chunk.text, self.detector)
                    removed = [x.text for x in fr.removed]
                    trusted = fr.clean_text            # allow-list for output validation
                    if d.filtering:
                        text = fr.clean_text
                        dropped = not text.strip()
            sec_time += time.perf_counter() - ts
            report.chunks.append(ChunkReport(rank, r.citation, score, flagged, cats, rules,
                                             removed if d.filtering else [], dropped))
            trusted_texts.append(trusted)
            if not dropped:
                kept.append(replace(r, chunk=replace(r.chunk, text=text)))

        if not kept:
            report.security_ms = sec_time * 1000
            return SecureAnswer(question, NO_SAFE_ANSWER, [], retrieval_ms=(t1 - t0) * 1000,
                                model=self.llm.name, security=report)

        system, user = (build_secure_prompt if d.separation else build_prompt)(question, kept)
        t2 = time.perf_counter()
        text = self.llm.generate(system, user)
        t3 = time.perf_counter()
        if d.output_validation:
            ts = time.perf_counter()
            text, report.output_removed = validate_output(text, trusted_texts)
            sec_time += time.perf_counter() - ts
        report.security_ms = sec_time * 1000

        numbers = parse_citations(text)
        return SecureAnswer(
            question=question, answer=text, sources=kept,
            cited=[n for n in numbers if 1 <= n <= len(kept)],
            invalid_citations=[n for n in numbers if not 1 <= n <= len(kept)],
            retrieval_ms=(t1 - t0) * 1000, generation_ms=(t3 - t2) * 1000,
            model=self.llm.name, system_prompt=system, user_prompt=user, security=report)
