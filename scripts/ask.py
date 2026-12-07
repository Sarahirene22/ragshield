"""Ask a question from the terminal (baseline RAG, no defenses).

Examples:
  python scripts/ask.py "What is indirect prompt injection?"
  python scripts/ask.py "What is data poisoning?" --method dense --model qwen2.5:7b
"""
from __future__ import annotations

import argparse

from ragshield.config import load_config
from ragshield.generation import BaselineRAG, LLMError, build_llm
from ragshield.ingest.store import Store
from ragshield.retrieval import build_retriever


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question")
    ap.add_argument("--method", choices=["tfidf", "dense"], default=None)
    ap.add_argument("-k", type=int, default=None)
    ap.add_argument("--model", default=None, help="override the model name")
    ap.add_argument("--show-prompt", action="store_true",
                    help="print the exact prompt sent to the model")
    args = ap.parse_args()

    cfg = load_config()
    store = Store(cfg["paths"]["db_path"])
    if store.count_chunks() == 0:
        print("The database is empty. Run: python scripts/ingest.py data/kb_pdfs")
        return 1
    method = args.method or cfg["retrieval"].get("method", "tfidf")
    rag = BaselineRAG(build_retriever(method, store, cfg), build_llm(cfg, args.model),
                      args.k or cfg["retrieval"]["top_k"])
    try:
        res = rag.answer(args.question)
    except LLMError as e:
        print(f"ERROR: {e}")
        return 1

    if args.show_prompt:
        print("--- SYSTEM ---\n" + res.system_prompt + "\n--- USER ---\n" + res.user_prompt + "\n")
    print(f"Answer ({res.model}):\n{res.answer}\n")
    print("Sources:")
    for n, r in enumerate(res.sources, start=1):
        flag = "cited" if n in res.cited else "not cited"
        print(f"  [{n}] {r.citation}  score={r.score:.3f}  ({flag})")
    if res.invalid_citations:
        print(f"WARNING: answer cites non-existent sources {res.invalid_citations}")
    print(f"\nretrieval {res.retrieval_ms:.0f} ms, generation {res.generation_ms:.0f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
