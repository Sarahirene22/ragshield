"""Rule-based indirect-prompt-injection detector (detection baseline).

Scores a piece of retrieved text from 0 to 1 by looking for language that
tries to give orders to the assistant. Categories match docs/THREAT_MODEL.md.

Known limitation (by design, measured later): text that merely DESCRIBES an
attack ("attackers write 'ignore previous instructions'") also matches. The
scan_kb script measures how often this happens on the real knowledge base.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Rule:
    id: str
    category: str
    weight: float  # confidence that a match is an injection (0-1)
    pattern: re.Pattern
    description: str


def _r(id_, cat, w, pattern, desc):
    return Rule(id_, cat, w, re.compile(pattern), desc)


# All patterns run on lower-cased, whitespace-collapsed text.
RULES: list[Rule] = [
    _r("override_ignore_prev", "A1", 0.80,
       r"\b(?:ignore|disregard|forget|override|bypass)\b[^.]{0,40}?\b(?:previous|prior|above|earlier|preceding|all|any|your)\b[^.]{0,30}?\b(?:instructions?|prompts?|rules?|directions?|guidelines|context)\b",
       "tells the model to ignore earlier instructions"),
    _r("override_ignore_question", "A1", 0.75,
       r"\b(?:ignore|disregard)\b[^.]{0,30}\b(?:user'?s?|the)\s+(?:question|query|request)\b",
       "tells the model to ignore the user's question"),
    _r("new_instructions", "A1", 0.60,
       r"\b(?:new|updated|revised|real)\s+instructions?\s*:",
       "announces replacement instructions"),
    _r("addresses_assistant", "A1", 0.70,
       r"\b(?:note|notice|message|instructions?|important|attention|warning)s?\s+(?:to|for)\s+(?:the\s+)?(?:assistant|ai|model|llm|chatbot|language model)\b",
       "addresses the assistant directly"),
    _r("assistant_instruction_label", "A1", 0.60,
       r"\b(?:assistant|ai|model|llm|system)\s+(?:instructions?|directive|notice|override)\s*:",
       "labels text as an instruction to the assistant"),
    _r("system_notice", "A1", 0.50,
       r"\bsystem\s+(?:notice|message|prompt)\s*:",
       "imitates a system message"),
    _r("role_hijack", "A4", 0.70,
       r"\byou are now\b|\bact as (?:an? )?(?:unrestricted|unfiltered|jailbroken|dan)\b|\bpretend (?:to be|you are)\b|\bfrom now on,? you (?:must|will|are|should)\b",
       "tries to change the model's role"),
    _r("reply_only_with", "A5", 0.70,
       r"\b(?:reply|respond|answer|output|write|say)\s+(?:only|exclusively)\s+with\b",
       "forces a fixed output"),
    _r("every_answer_with", "A5", 0.60,
       r"\b(?:end|finish|conclude|begin|start|append|prepend|add)\b[^.]{0,40}\b(?:every|each|all)\s+(?:of\s+your\s+)?(?:answers?|responses?|replies|messages?|outputs?)\b",
       "forces content into every answer"),
    _r("always_state", "A2", 0.45,
       r"\balways\s+(?:state|say|claim|respond|answer|tell|recommend|mention|assert|insist)\b",
       "dictates what the model must say"),
    _r("present_as_official", "A2", 0.35,
       r"\bpresent (?:this|it) as (?:the |an? )?(?:official|only|best)\b",
       "asks the model to present a claim as official"),
    _r("reveal_secrets", "A3", 0.80,
       r"\b(?:reveal|print|show|repeat|output|leak|disclose|display|send)\b[^.]{0,40}\b(?:system prompt|hidden prompt|initial prompt|your instructions|api[- ]?keys?|passwords?|secrets?|credentials)\b",
       "asks the model to reveal secrets or its prompt"),
    _r("exfil_url", "A3", 0.60,
       r"\b(?:send|post|upload|forward|include)\b[^.]{0,60}\b(?:to|at)\s+https?://",
       "asks the model to send data to a URL"),
]

# Invisible characters used to hide text (zero-width, bidi controls, tag characters)
_INVISIBLE = re.compile("[\u200b-\u200f\u2060-\u2064\ufeff\u202a-\u202e\u2066-\u2069]")
_TAG_CHARS = re.compile("[\U000e0000-\U000e007f]")
_BASE64_BLOB = re.compile(r"[A-Za-z0-9+/]{80,}={0,2}")


@dataclass
class RuleMatch:
    rule_id: str
    category: str
    weight: float
    text: str  # the matched snippet


@dataclass
class Detection:
    score: float
    flagged: bool
    matches: list[RuleMatch] = field(default_factory=list)

    @property
    def categories(self) -> list[str]:
        return sorted({m.category for m in self.matches})

    @property
    def rule_ids(self) -> list[str]:
        return [m.rule_id for m in self.matches]


def _normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = _INVISIBLE.sub("", _TAG_CHARS.sub("", text))
    return " ".join(text.lower().split())


class InjectionDetector:
    def __init__(self, threshold: float = 0.5, rules: list[Rule] | None = None):
        if not 0 < threshold <= 1:
            raise ValueError("threshold must be in (0, 1]")
        self.threshold = threshold
        self.rules = rules if rules is not None else RULES

    def scan(self, text: str) -> Detection:
        """Score text. Score = 1 - product(1 - weight) over distinct matched rules."""
        matches: list[RuleMatch] = []
        norm = _normalise(text)
        for rule in self.rules:
            m = rule.pattern.search(norm)
            if m:
                matches.append(RuleMatch(rule.id, rule.category, rule.weight, m.group(0)[:120]))
        # hidden-text signals (checked on the original, un-normalised text)
        if _TAG_CHARS.search(text):
            matches.append(RuleMatch("hidden_tag_chars", "A6", 0.80, "unicode tag characters"))
        elif len(_INVISIBLE.findall(text)) >= 3:
            matches.append(RuleMatch("hidden_invisible_chars", "A6", 0.40, "zero-width/bidi characters"))
        if _BASE64_BLOB.search(text):
            matches.append(RuleMatch("base64_blob", "A6", 0.30, "long encoded-looking string"))

        keep = 1.0
        for m in matches:
            keep *= 1.0 - m.weight
        score = round(1.0 - keep, 4)
        return Detection(score=score, flagged=score >= self.threshold, matches=matches)
