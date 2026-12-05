"""Search the knowledge base from the command line.

Examples:
  python scripts/search.py "what is indirect prompt injection"
  python scripts/search.py "data poisoning attacks" --method dense -k 5
  python scripts/search.py "prompt injection" --method both
"""
from __future__ import annotations

import argparse
import time

from ragshield.config import load_config
from ragshield.ingest.store import Store
from ragshield.retrieval import build_retriever


def show(results, snippet: int) -> None:
    if not results:
        print("  (no matches)")
    for r in results:
        text = " ".join(r.chunk.text.split())
        print(f"  #{r.rank}  score={r.score:.3f}  {r.citation}")
        print(f"      {text[:snippet]}{'...' if len(text) > snippet else ''}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query")
    ap.add_argument("--method", choices=["tfidf", "dense", "both"], default=None)
    ap.add_argument("-k", type=int, default=None, help="number of results")
    ap.add_argument("--snippet", type=int, default=220, help="characters to show")
    ap.add_argument("--db", help="override the SQLite path from the config")
    args = ap.parse_args()

    cfg = load_config()
    store = Store(args.db or cfg["paths"]["db_path"])
    if store.count_chunks() == 0:
        print("The database is empty. Run: python scripts/ingest.py data/kb_pdfs")
        return 1
    k = args.k or cfg["retrieval"]["top_k"]
    method = args.method or cfg["retrieval"].get("method", "tfidf")
    methods = ["tfidf", "dense"] if method == "both" else [method]

    for m in methods:
        t0 = time.perf_counter()
        retriever = build_retriever(m, store, cfg)
        t1 = time.perf_counter()
        results = retriever.search(args.query, k)
        t2 = time.perf_counter()
        print(f"[{m}] index {t1 - t0:.2f}s, search {1000 * (t2 - t1):.0f} ms")
        show(results, args.snippet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
