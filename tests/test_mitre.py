from ragshield.mitre import MAX_BLOCK_CHARS, build_kb_text, clean_description, shorten


def tech(tid, name, phase, desc, **extra):
    return {"type": "attack-pattern", "name": name, "description": desc,
            "kill_chain_phases": [{"kill_chain_name": "mitre-attack", "phase_name": phase}],
            "external_references": [{"source_name": "mitre-attack", "external_id": tid}], **extra}


BUNDLE = {"objects": [
    {"type": "x-mitre-collection", "x_mitre_version": "99.9"},
    {"type": "x-mitre-tactic", "name": "Execution", "x_mitre_shortname": "execution",
     "description": "The adversary is trying to run malicious code.",
     "external_references": [{"source_name": "mitre-attack", "external_id": "TA0002"}]},
    {"type": "x-mitre-tactic", "name": "Initial Access", "x_mitre_shortname": "initial-access",
     "description": "The adversary is trying to get into your network.",
     "external_references": [{"source_name": "mitre-attack", "external_id": "TA0001"}]},
    tech("T1566", "Phishing", "initial-access",
         "Adversaries may send [phishing](https://x.org/T1566) messages.(Citation: Foo 1) "
         "Phishing uses <code>social engineering</code>."),
    tech("T1059", "Command and Scripting Interpreter", "execution", "Adversaries may abuse interpreters."),
    tech("T1059.001", "PowerShell", "execution", "sub-technique", x_mitre_is_subtechnique=True),
    tech("T0000", "Revoked one", "execution", "gone", revoked=True),
    tech("T0001", "Deprecated one", "execution", "gone", x_mitre_deprecated=True),
]}


def test_clean_description_strips_citations_links_and_tags():
    out = clean_description(BUNDLE["objects"][3]["description"])
    assert out == "Adversaries may send phishing messages. Phishing uses social engineering."


def test_shorten_keeps_whole_sentences_and_handles_one_long_sentence():
    assert shorten("One. Two. Three.", 10) == "One. Two."
    assert shorten("word " * 200, 50).endswith("...")
    assert len(shorten("word " * 200, 50)) <= 53


def test_build_kb_text_filters_and_formats():
    text, counts = build_kb_text(BUNDLE)
    assert counts == {"version": "99.9", "tactics": 2, "techniques": 2}
    assert "version 99.9" in text and "The MITRE Corporation" in text
    assert "technique T1566 Phishing (tactic: Initial Access)." in text
    assert "T1059 Command and Scripting Interpreter (tactic: Execution)" in text
    assert "T1059.001" not in text and "Revoked" not in text and "Deprecated" not in text
    assert "tactic TA0001 Initial Access." in text
    assert "Citation" not in text and "](http" not in text and "<code>" not in text


def test_blocks_fit_in_one_chunk_and_search_finds_the_technique():
    from ragshield.ingest.chunking import chunk_text
    from ragshield.ingest.store import Store
    from ragshield.retrieval.tfidf import TfidfRetriever

    text, _ = build_kb_text(BUNDLE)
    assert all(len(b) <= MAX_BLOCK_CHARS for b in text.strip().split("\n\n")[1:])
    s = Store(":memory:")
    rows = [{"chunk_index": i, "location": "document", "page": None, "char_start": c.start,
             "char_end": c.end, "text": c.text} for i, c in enumerate(chunk_text(text, 500, 80))]
    s.add_document("mitre.txt", "txt", "h", "t", rows)
    top = TfidfRetriever(s.get_chunks()).search("What is the Phishing technique in MITRE ATT&CK?", 1)[0]
    assert "T1566" in top.chunk.text
