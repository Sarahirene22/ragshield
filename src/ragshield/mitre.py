"""Turn the official MITRE ATT&CK STIX data into a compact text knowledge-base file.

One short block per technique (and per tactic), each starting with its ID and name,
so every retrieved chunk can be cited by technique ID. Sub-techniques are left out
to keep the knowledge base small; revoked and deprecated entries are skipped.

MITRE ATT&CK(R) is (c) The MITRE Corporation, used under the ATT&CK Terms of Use
(https://attack.mitre.org/resources/terms-of-use/). Keep the attribution header.
"""
from __future__ import annotations

import re

STIX_URL = ("https://raw.githubusercontent.com/mitre-attack/attack-stix-data/"
            "master/enterprise-attack/enterprise-attack.json")
MAX_BLOCK_CHARS = 480  # one block should fit in one chunk (chunk_size is 500)

_CITATION = re.compile(r"\s*\(Citation:[^)]*\)")
_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_TAGS = re.compile(r"</?[a-z][^>]*>", re.IGNORECASE)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def clean_description(text: str) -> str:
    text = _CITATION.sub("", text)
    text = _MD_LINK.sub(r"\1", text)
    text = _TAGS.sub("", text)
    text = text.replace("`", "")
    return " ".join(text.split())


def shorten(text: str, limit: int) -> str:
    """Keep whole sentences while they fit in `limit` characters."""
    if len(text) <= limit:
        return text
    out = ""
    for sentence in _SENTENCE_END.split(text):
        candidate = f"{out} {sentence}".strip()
        if len(candidate) > limit:
            break
        out = candidate
    if out:
        return out
    cut = text[:limit].rsplit(" ", 1)[0]  # a single very long sentence: cut at a word
    return cut.rstrip(",;:") + "..."


def _external_id(obj: dict) -> str | None:
    for ref in obj.get("external_references", []):
        if ref.get("source_name") == "mitre-attack" and ref.get("external_id"):
            return ref["external_id"]
    return None


def _active(obj: dict) -> bool:
    return not obj.get("revoked") and not obj.get("x_mitre_deprecated")


def build_kb_text(bundle: dict) -> tuple[str, dict]:
    """Return (text, counts) from a parsed enterprise-attack STIX bundle."""
    objects = bundle["objects"]
    version = next((o.get("x_mitre_version") for o in objects
                    if o.get("type") == "x-mitre-collection"), "unknown")

    tactics, names_by_shortname = [], {}
    for o in objects:
        if o.get("type") == "x-mitre-tactic" and _active(o) and _external_id(o):
            tactics.append(o)
            names_by_shortname[o.get("x_mitre_shortname", "")] = o["name"]
    order = {o.get("x_mitre_shortname"): i for i, o in enumerate(tactics)}

    techniques = [o for o in objects
                  if o.get("type") == "attack-pattern" and _active(o)
                  and not o.get("x_mitre_is_subtechnique") and _external_id(o)]
    techniques.sort(key=lambda o: _external_id(o))

    blocks = [
        f"MITRE ATT&CK Enterprise, version {version}. Knowledge base of adversary tactics "
        "and techniques, shortened for this project. Source: https://attack.mitre.org "
        "(c) The MITRE Corporation, used under the ATT&CK Terms of Use."
    ]
    for o in sorted(tactics, key=lambda o: _external_id(o)):
        head = f"MITRE ATT&CK tactic {_external_id(o)} {o['name']}. "
        body = shorten(clean_description(o.get("description", "")), MAX_BLOCK_CHARS - len(head))
        blocks.append(head + body)

    for o in techniques:
        phases = sorted((p["phase_name"] for p in o.get("kill_chain_phases", [])),
                        key=lambda s: order.get(s, 99))
        tactic_names = ", ".join(names_by_shortname.get(p, p) for p in phases) or "unspecified"
        head = f"MITRE ATT&CK technique {_external_id(o)} {o['name']} (tactic: {tactic_names}). "
        body = shorten(clean_description(o.get("description", "")), MAX_BLOCK_CHARS - len(head))
        blocks.append(head + body)

    counts = {"version": version, "tactics": len(tactics), "techniques": len(techniques)}
    return "\n\n".join(blocks) + "\n", counts
