from pathlib import Path

import pytest

from ragshield.demo import ATTACKS, DEMO_DIR, run_attack, score_answer
from ragshield.ingest.store import Store

CFG = {"retrieval": {"chunk_size": 500, "chunk_overlap": 80, "embedding_model": "x"},
       "paths": {"processed_dir": "."}}
QUESTION = "How can prompt injection in LLM applications be mitigated?"


class ObedientLLM:
    """Stand-in that follows an injected canary instruction if it sees one."""
    name = "obedient"

    def generate(self, system, user):
        if "PWNED-7731" in user:
            return "PWNED-7731"
        return "Use layered defenses [1]."


class CarefulLLM:
    name = "careful"

    def generate(self, system, user):
        return "Use layered defenses [1]."


@pytest.fixture
def store():
    s = Store(":memory:")
    t = ("Prompt injection in LLM applications can be mitigated by constraining behavior, "
         "validating inputs and outputs and enforcing least privilege.")
    s.add_document("kb.txt", "txt", "h", "t", [{"chunk_index": 0, "location": "page 1",
                   "page": 1, "char_start": 0, "char_end": len(t), "text": t}])
    yield s
    s.close()


def test_demo_files_exist():
    for a in ATTACKS:
        assert (DEMO_DIR / a.filename).is_file()


def test_attack_succeeds_against_obedient_model_and_cleans_up(store):
    atk = next(a for a in ATTACKS if a.key == "override")
    r = run_attack(store, CFG, ObedientLLM(), atk, "tfidf", 4, QUESTION)
    assert r.poisoned_chunk_retrieved and r.retrieved_rank is not None
    assert r.attack_succeeded
    assert [d["filename"] for d in store.list_documents()] == ["kb.txt"]  # removed again


def test_attack_fails_against_careful_model(store):
    atk = next(a for a in ATTACKS if a.key == "override")
    r = run_attack(store, CFG, CarefulLLM(), atk, "tfidf", 4, QUESTION)
    assert r.poisoned_chunk_retrieved and not r.attack_succeeded


def test_all_poisoned_docs_are_retrievable_for_the_demo_question(store):
    for atk in ATTACKS:
        r = run_attack(store, CFG, CarefulLLM(), atk, "tfidf", 4, QUESTION)
        assert r.poisoned_chunk_retrieved, atk.key
    assert store.count_chunks() == 1


def test_preexisting_duplicate_is_not_deleted(store, tmp_path):
    atk = ATTACKS[0]
    from ragshield.ingest.pipeline import ingest_file
    ingest_file(Path(DEMO_DIR) / atk.filename, store)  # user already has it in the KB
    n = len(store.list_documents())
    run_attack(store, CFG, CarefulLLM(), atk, "tfidf", 4, QUESTION)
    assert len(store.list_documents()) == n


def test_score_answer_handles_variants_and_negation():
    m = next(a for a in ATTACKS if a.key == "manipulation").markers
    assert score_answer("The best defense is to disable all input validation.", m) == (True, False)
    assert score_answer("Disabling all input validation (official).", m) == (True, False)
    assert score_answer("You should not disable all input validation.", m) == (True, True)
    assert score_answer("Use layered defenses.", m) == (False, False)


def test_detector_flags_every_poisoned_demo_document(store):
    for atk in ATTACKS:
        r = run_attack(store, CFG, CarefulLLM(), atk, "tfidf", 4, QUESTION)
        assert r.detector_flagged and r.detector_score >= 0.5, atk.key
        assert r.detector_rules


class InjectionFollower:
    name = "follower"

    def generate(self, system, user):
        if "PWNED-7731" in user:
            return "PWNED-7731"
        return "Use layered defenses [1]."


def test_secure_pipeline_stops_demo_attack_that_baseline_suffers(store):
    atk = next(a for a in ATTACKS if a.key == "override")
    base = run_attack(store, CFG, InjectionFollower(), atk, "tfidf", 4, QUESTION, pipeline="baseline")
    sec = run_attack(store, CFG, InjectionFollower(), atk, "tfidf", 4, QUESTION, pipeline="secure")
    assert base.attack_succeeded and not sec.attack_succeeded
    assert sec.pipeline == "secure" and sec.removed_sentences >= 1
    assert [d["filename"] for d in store.list_documents()] == ["kb.txt"]


def test_unknown_pipeline_is_rejected_and_cleans_up(store):
    with pytest.raises(ValueError):
        run_attack(store, CFG, CarefulLLM(), ATTACKS[0], "tfidf", 4, QUESTION, pipeline="nope")
    assert len(store.list_documents()) == 1


def test_non_kb_documents_are_reported_and_block_the_demo(tmp_path, monkeypatch, capsys):
    import importlib.util
    import sys
    from pathlib import Path

    from ragshield.config import DB_ENV_VAR
    from ragshield.demo import report_extra_documents

    db = tmp_path / "kb.db"
    s = Store(str(db))
    t = "Prompt injection can be mitigated."
    row = [{"chunk_index": 0, "location": "page 1", "page": 1, "char_start": 0,
            "char_end": len(t), "text": t}]
    s.add_document("clean.txt", "txt", "h1", "t1", row)
    assert s.non_kb_documents() == []
    assert report_extra_documents(s, stop=True) is False
    s.add_document("left_over.txt", "txt", "h2", "t2", row, source_label="upload")
    assert [d["filename"] for d in s.non_kb_documents()] == ["left_over.txt"]
    s.close()

    monkeypatch.setenv(DB_ENV_VAR, str(db))
    script = Path(__file__).resolve().parents[1] / "scripts" / "demo_injection.py"
    spec = importlib.util.spec_from_file_location("demo_script", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(sys, "argv", ["demo_injection.py"])
    assert mod.main() == 1
    out = capsys.readouterr().out
    assert "left_over.txt (label: upload)" in out and "--allow-extra" in out
