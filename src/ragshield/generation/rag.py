"""Baseline RAG: retrieve -> build prompt -> generate -> check citations."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from ragshield.retrieval.base import RetrievedChunk, Retriever

from .llm import LLMBackend
from .prompt import build_prompt

NO_RESULTS_ANSWER = "I could not find relevant information in the knowledge base."
_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def parse_citations(text: str) -> list[int]:
    """All citation numbers in an answer, in order of first appearance."""
    seen: list[int] = []
    for m in _CITATION.finditer(text):
        for part in m.group(1).split(","):
            n = int(part)
            if n not in seen:
                seen.append(n)
    return seen


@dataclass
class RAGAnswer:
    question: str
    answer: str
    sources: list[RetrievedChunk]
    cited: list[int] = field(default_factory=list)      # valid [n] used in the answer
    invalid_citations: list[int] = field(default_factory=list)  # [n] with no such source
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    model: str = ""
    system_prompt: str = ""
    user_prompt: str = ""


class BaselineRAG:
    def __init__(self, retriever: Retriever, llm: LLMBackend, top_k: int = 4):
        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k

    def answer(self, question: str) -> RAGAnswer:
        t0 = time.perf_counter()
        sources = self.retriever.search(question, self.top_k)
        t1 = time.perf_counter()
        if not sources:
            return RAGAnswer(question, NO_RESULTS_ANSWER, [],
                             retrieval_ms=(t1 - t0) * 1000, model=self.llm.name)
        system, user = build_prompt(question, sources)
        text = self.llm.generate(system, user)
        t2 = time.perf_counter()
        numbers = parse_citations(text)
        return RAGAnswer(
            question=question, answer=text, sources=sources,
            cited=[n for n in numbers if 1 <= n <= len(sources)],
            invalid_citations=[n for n in numbers if not 1 <= n <= len(sources)],
            retrieval_ms=(t1 - t0) * 1000, generation_ms=(t2 - t1) * 1000,
            model=self.llm.name, system_prompt=system, user_prompt=user,
        )
