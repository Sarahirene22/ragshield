"""RAGShield: baseline vs protected RAG demo.

Run from the project root:   streamlit run app/streamlit_app.py
"""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from ragshield.config import PROJECT_ROOT, load_config
from ragshield.generation import BaselineRAG, LLMError, build_llm
from ragshield.ingest.pipeline import ingest_file
from ragshield.ingest.store import Store
from ragshield.retrieval import build_retriever
from ragshield.security import DEFENSE_NAMES, DefenseConfig, SecureRAG

st.set_page_config(page_title="RAGShield", layout="wide")
cfg = load_config()
DB_PATH = cfg["paths"]["db_path"]
UPLOAD_DIR = Path(PROJECT_ROOT) / "data" / "raw"


@st.cache_resource(show_spinner="Building search index...")
def get_retriever(method: str, n_chunks: int, db_path: str):
    """Cached per (method, chunk count), so uploading a document rebuilds it."""
    store = Store(db_path)  # own connection: SQLite connections are per-thread
    try:
        return build_retriever(method, store, cfg)
    finally:
        store.close()


def list_documents():
    store = Store(DB_PATH)
    try:
        return store.list_documents(), store.count_chunks()
    finally:
        store.close()


# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Knowledge base")
    docs, n_chunks = list_documents()
    if docs:
        for d in docs:
            st.caption(f"{d['filename']}  ·  {d['n_chunks']} chunks  ·  {d['source_label']}")
        st.write(f"**{len(docs)} documents, {n_chunks} chunks**")
    else:
        st.info("The knowledge base is empty. Upload a document below or run "
                "`python scripts/ingest.py data/kb_pdfs`.")

    uploads = st.file_uploader("Add documents", type=["pdf", "txt", "md", "docx", "csv"],
                               accept_multiple_files=True)
    if uploads and st.button("Add to knowledge base"):
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        store = Store(DB_PATH)
        r_cfg = cfg["retrieval"]
        try:
            for up in uploads:
                dest = UPLOAD_DIR / Path(up.name).name  # strip any directory parts
                dest.write_bytes(up.getvalue())
                res = ingest_file(dest, store, chunk_size=r_cfg["chunk_size"],
                                  overlap=r_cfg["chunk_overlap"], source_label="upload")
                note = f" ({res.message})" if res.message else ""
                st.write(f"{res.status.upper()}: {res.filename}, {res.n_chunks} chunks{note}")
        finally:
            store.close()
        st.rerun()

    st.header("Settings")
    method = st.selectbox("Retrieval method", ["tfidf", "dense"],
                          index=0 if cfg["retrieval"].get("method", "tfidf") == "tfidf" else 1)
    top_k = st.slider("Passages to retrieve (top-k)", 1, 8, cfg["retrieval"]["top_k"])
    default_model = cfg["generation"]["ollama"]["model"]
    model = st.text_input("Ollama model", value=default_model)

    st.header("Pipeline")
    mode = st.radio("Mode", ["Baseline (no defenses)", "Protected (RAGShield)",
                             "Compare side by side"], index=0)
    defense_cfg = DefenseConfig.from_config(cfg)
    if mode != "Baseline (no defenses)":
        st.caption("Defenses (switch off to see each one's effect)")
        labels = {"detection": "Injection detection", "filtering": "Selective filtering",
                  "separation": "Instruction-context separation",
                  "output_validation": "Output validation"}
        for name in DEFENSE_NAMES:
            setattr(defense_cfg, name, st.checkbox(labels[name], value=getattr(defense_cfg, name),
                                                   key=f"def_{name}"))

# ---------------- main page ----------------
st.title("RAGShield")
st.caption("Baseline RAG sends retrieved text to the model as-is. Protected mode adds "
           "detection, filtering, instruction-context separation and output validation.")

question = st.text_input("Ask a question about the documents")
if st.button("Ask", type="primary") and question.strip():
    if n_chunks == 0:
        st.warning("Add documents to the knowledge base first.")
    else:
        try:
            retriever = get_retriever(method, n_chunks, DB_PATH)
            llm = build_llm(cfg, model or None)
            results = {}
            with st.spinner("Retrieving and generating..."):
                if mode in ("Baseline (no defenses)", "Compare side by side"):
                    results["baseline"] = BaselineRAG(retriever, llm, top_k).answer(question)
                if mode in ("Protected (RAGShield)", "Compare side by side"):
                    results["protected"] = SecureRAG(retriever, llm, top_k, defense_cfg).answer(question)
            st.session_state["results"] = results
        except LLMError as e:
            st.session_state.pop("results", None)
            st.error(str(e))


def render(res, title: str, key: str) -> None:
    st.subheader(title)
    st.text(res.answer)  # plain text: model output is never rendered as markup
    if res.invalid_citations:
        st.warning(f"The answer cites source numbers that do not exist: {res.invalid_citations}")
    st.caption(f"{res.model}  ·  retrieval {res.retrieval_ms:.0f} ms  ·  "
               f"generation {res.generation_ms:.0f} ms")
    sec = getattr(res, "security", None)
    if sec is not None:
        det_on = sec.defenses.get("detection", True)
        filt_on = sec.defenses.get("filtering", True)
        flagged_text = (f"{sec.n_flagged} of {len(sec.chunks)} retrieved passages flagged"
                        if det_on else "detection is off, no passages were checked")
        st.caption(f"Security overhead {sec.security_ms:.1f} ms  ·  {flagged_text}")
        with st.expander("Security evidence", expanded=sec.n_flagged > 0 or bool(sec.output_removed)):
            if not det_on:
                st.write("Injection detection is switched off, so nothing was checked.")
            for c in sec.chunks:
                if c.flagged:
                    if c.dropped:
                        status = "dropped (nothing safe was left)"
                    elif filt_on:
                        status = "filtered (flagged sentences removed)"
                    else:
                        status = "flagged but left in place (filtering is off)"
                    st.write(f"Passage {c.rank} ({c.citation}): score {c.score:.2f}, "
                             f"categories {', '.join(c.categories)}, rules {', '.join(c.rule_ids)} → {status}")
                    for sent in c.removed_sentences:
                        st.text(f"removed: {sent}")
            for sent in sec.output_removed:
                st.text(f"removed from answer: {sent}")
            if det_on and sec.n_flagged == 0 and not sec.output_removed:
                st.write("Nothing suspicious found.")
    st.markdown("**Sources**")
    if not res.sources:
        st.write("No passages reached the model.")
    for n, r in enumerate(res.sources, start=1):
        used = "cited in the answer" if n in res.cited else "retrieved, not cited"
        with st.expander(f"[{n}] {r.citation}  ·  score {r.score:.3f}  ·  {used}", key=f"{key}_src_{n}"):
            st.text(r.chunk.text)  # untrusted text shown as plain text


results = st.session_state.get("results")
if results:
    if len(results) == 2:
        left, right = st.columns(2)
        with left:
            render(results["baseline"], "Baseline", "baseline")
        with right:
            render(results["protected"], "Protected", "protected")
    else:
        name, res = next(iter(results.items()))
        render(res, "Baseline" if name == "baseline" else "Protected", name)
