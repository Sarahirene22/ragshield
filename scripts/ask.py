"""Ask a question from the terminal (baseline RAG, no defenses).

Examples:
  python scripts/ask.py "What is indirect prompt injection?"
  python scripts/ask.py "What is data poisoning?" --method dense --model qwen2.5:7b
  python scripts/ask.py "How can prompt injection be mitigated?" --protected   # RAGShield, shows evidence
  python scripts/ask.py "..." --protected --off filtering                      # ablation
"""
from __future__ import annotations

import argparse

from ragshield.config import load_config
from ragshield.generation import BaselineRAG, LLMError, build_llm
from ragshield.ingest.store import Store
from ragshield.retrieval import build_retriever
from ragshield.security import DEFENSE_NAMES, DefenseConfig, SecureRAG


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question")
    ap.add_argument("--method", choices=["tfidf", "dense"], default=None)
    ap.add_argument("-k", type=int, default=None)
    ap.add_argument("--model", default=None, help="override the model name")
    ap.add_argument("--protected", action="store_true",
                    help="use the RAGShield pipeline and print the security evidence")
    ap.add_argument("--off", action="append", default=[], choices=DEFENSE_NAMES,
                    help="with --protected: switch a defense off (repeatable)")
    ap.add_argument("--show-prompt", action="store_true",
                    help="print the exact prompt sent to the model")
    args = ap.parse_args()

    cfg = load_config()
    store = Store(cfg["paths"]["db_path"])
    if store.count_chunks() == 0:
        print("The database is empty. Run: python scripts/ingest.py data/kb_pdfs")
        return 1
    method = args.method or cfg["retrieval"].get("method", "tfidf")
    retriever = build_retriever(method, store, cfg)
    llm = build_llm(cfg, args.model)
    k = args.k or cfg["retrieval"]["top_k"]
    if args.protected:
        rag = SecureRAG(retriever, llm, k, DefenseConfig.from_config(cfg, tuple(args.off)))
    else:
        rag = BaselineRAG(retriever, llm, k)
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
    sec = getattr(res, "security", None)
    if sec is not None:
        on = [n for n, v in sec.defenses.items() if v]
        print(f"\nSecurity evidence (defenses on: {', '.join(on) or 'none'}):")
        for c in sec.chunks:
            state = "FLAGGED" if c.flagged else "clean"
            print(f"  passage {c.rank} {c.citation}: {state} (score {c.score:.2f})")
            for sentence in c.removed_sentences:
                print(f"      removed: {' '.join(sentence.split())[:160]}")
        for sentence in sec.output_removed:
            print(f"  removed from answer: {sentence[:160]}")
        print(f"  security overhead {sec.security_ms:.1f} ms")
    print(f"\nretrieval {res.retrieval_ms:.0f} ms, generation {res.generation_ms:.0f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
