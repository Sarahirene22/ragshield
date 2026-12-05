import re

import numpy as np
import pytest

from ragshield.ingest.store import Store
from ragshield.retrieval import build_retriever
from ragshield.retrieval.dense import DenseRetriever
from ragshield.retrieval.tfidf import TfidfRetriever

DOCS = {
    "owasp.txt": [
        "Prompt injection manipulates a large language model through crafted inputs.",
        "Insecure output handling occurs when model output is passed to other systems.",
    ],
    "nist.txt": [
        "Data poisoning attacks corrupt the training data of a machine learning model.",
        "Evasion attacks modify test samples to cause misclassification at deployment.",
    ],
    "cooking.txt": ["Boil the pasta for ten minutes and add salt to the water."],
}


def _rows(texts):
    return [{"chunk_index": i, "location": f"page {i + 1}", "page": i + 1,
             "char_start": 0, "char_end": len(t), "text": t}
            for i, t in enumerate(texts)]


@pytest.fixture
def store():
    s = Store(":memory:")
    for n, (name, texts) in enumerate(DOCS.items()):
        s.add_document(name, "txt", f"f{n}", f"t{n}", _rows(texts))
    yield s
    s.close()


def fake_embedder_factory():
    """Hashing bag-of-words embedder: deterministic, no model download."""
    calls = {"n": 0}

    def embed(texts):
        calls["n"] += 1
        out = np.zeros((len(texts), 128), dtype="float32")
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z]+", t.lower()):
                out[i, hash(w) % 128] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)

    return embed, calls


# ---------- TF-IDF ----------
def test_tfidf_finds_relevant_chunk_with_citation(store):
    r = TfidfRetriever(store.get_chunks()).search("what is prompt injection", k=3)
    assert r[0].chunk.filename == "owasp.txt"
    assert "Prompt injection" in r[0].chunk.text
    assert r[0].rank == 1 and r[0].method == "tfidf"
    assert r[0].citation == "owasp.txt, page 1 (chunk 0)"


def test_tfidf_ranks_by_relevance(store):
    r = TfidfRetriever(store.get_chunks()).search("data poisoning training data", k=4)
    assert r[0].chunk.filename == "nist.txt" and "poisoning" in r[0].chunk.text
    assert [x.score for x in r] == sorted((x.score for x in r), reverse=True)


def test_tfidf_respects_k_and_no_match(store):
    ret = TfidfRetriever(store.get_chunks())
    assert len(ret.search("model attacks", k=1)) == 1
    assert ret.search("zzzqqq xylophone", k=4) == []
    assert ret.search("   ", k=4) == []
    assert ret.search("model", k=0) == []


def test_empty_store_is_rejected():
    with pytest.raises(ValueError):
        TfidfRetriever([])


# ---------- dense (FAISS), with a fake embedder ----------
def test_dense_search_returns_nearest(store):
    embed, _ = fake_embedder_factory()
    ret = DenseRetriever(store.get_chunks(), "fake-model", embedder=embed)
    r = ret.search("pasta boil salt water", k=2)
    assert r[0].chunk.filename == "cooking.txt"
    assert len(r) == 2 and r[0].score >= r[1].score
    assert r[0].method == "dense"


def test_dense_caches_embeddings(store, tmp_path):
    embed, calls = fake_embedder_factory()
    DenseRetriever(store.get_chunks(), "fake-model", embedder=embed, cache_dir=tmp_path)
    n_after_first = calls["n"]
    ret2 = DenseRetriever(store.get_chunks(), "fake-model", embedder=embed, cache_dir=tmp_path)
    assert calls["n"] == n_after_first  # second build used the cache
    assert list(tmp_path.glob("emb_*.npy"))
    assert ret2.search("prompt injection", k=1)[0].chunk.filename == "owasp.txt"


def test_dense_k_larger_than_corpus(store):
    embed, _ = fake_embedder_factory()
    ret = DenseRetriever(store.get_chunks(), "fake-model", embedder=embed)
    assert len(ret.search("model", k=50)) == len(store.get_chunks())


# ---------- factory ----------
def test_factory_builds_tfidf_and_rejects_unknown(store):
    cfg = {"retrieval": {"embedding_model": "x"}, "paths": {"processed_dir": "."}}
    assert build_retriever("tfidf", store, cfg).name == "tfidf"
    with pytest.raises(ValueError):
        build_retriever("bm25", store, cfg)
