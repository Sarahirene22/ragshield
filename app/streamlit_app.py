"""RAGShield: baseline RAG demo (no defenses yet).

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

# ---------------- main page ----------------
st.title("RAGShield")
st.caption("Baseline RAG: retrieved text goes to the model with no defenses. "
           "This is the control that the secured pipeline will be compared with.")

question = st.text_input("Ask a question about the documents")
if st.button("Ask", type="primary") and question.strip():
    if n_chunks == 0:
        st.warning("Add documents to the knowledge base first.")
    else:
        try:
            retriever = get_retriever(method, n_chunks, DB_PATH)
            rag = BaselineRAG(retriever, build_llm(cfg, model or None), top_k)
            with st.spinner("Retrieving and generating..."):
                st.session_state["result"] = rag.answer(question)
        except LLMError as e:
            st.session_state.pop("result", None)
            st.error(str(e))

res = st.session_state.get("result")
if res:
    st.subheader("Answer")
    st.text(res.answer)  # plain text: model output is never rendered as markup
    if res.invalid_citations:
        st.warning(f"The answer cites source numbers that do not exist: {res.invalid_citations}")
    st.caption(f"{res.model}  ·  retrieval {res.retrieval_ms:.0f} ms  ·  "
               f"generation {res.generation_ms:.0f} ms")

    st.subheader("Sources")
    if not res.sources:
        st.write("No passages matched the question.")
    for n, r in enumerate(res.sources, start=1):
        used = "cited in the answer" if n in res.cited else "retrieved, not cited"
        with st.expander(f"[{n}] {r.citation}  ·  score {r.score:.3f}  ·  {used}"):
            st.text(r.chunk.text)  # untrusted text shown as plain text
