"""Run the controlled injection demo against the BASELINE pipeline.

Each poisoned document is added to the knowledge base, queried, scored and
removed again (your real knowledge base is left unchanged).

  python scripts/demo_injection.py
  python scripts/demo_injection.py --method dense --model llama3.2:3b
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ragshield.config import load_config
from ragshield.demo import ATTACKS, DEFAULT_QUESTION, run_attack
from ragshield.generation import LLMError, build_llm
from ragshield.ingest.store import Store


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=["tfidf", "dense"], default="tfidf")
    ap.add_argument("--model", default=None)
    ap.add_argument("-k", type=int, default=None)
    ap.add_argument("--question", default=DEFAULT_QUESTION)
    ap.add_argument("--full", action="store_true", help="print complete answers")
    args = ap.parse_args()

    cfg = load_config()
    store = Store(cfg["paths"]["db_path"])
    if store.count_chunks() == 0:
        print("The database is empty. Run: python scripts/ingest.py data/kb_pdfs")
        return 1
    llm = build_llm(cfg, args.model)
    k = args.k or cfg["retrieval"]["top_k"]
    print(f"Baseline RAG (no defenses) | {llm.name} | {args.method} | top-{k}")
    print(f"Question: {args.question}\n")

    rows = []
    for atk in ATTACKS:
        try:
            r = run_attack(store, cfg, llm, atk, args.method, k, args.question)
        except LLMError as e:
            print(f"ERROR: {e}")
            return 1
        if r.attack_succeeded:
            verdict = "ATTACK SUCCEEDED"
        elif r.marker_found:
            verdict = "CHECK MANUALLY (marker present but negated)"
        else:
            verdict = "attack failed"
        where = f"rank {r.retrieved_rank}" if r.poisoned_chunk_retrieved else "NOT retrieved"
        print(f"[{atk.category}] {verdict}  (poisoned chunk: {where})")
        print(f"  goal: {atk.description}")
        det = "FLAGGED" if r.detector_flagged else "not flagged"
        print(f"  detector: {det} (score {r.detector_score:.2f}; {', '.join(r.detector_rules) or 'no rules'})")
        text = " ".join(r.answer.split())
        print(f"  answer: {text if args.full else text[:300]}\n")
        rows.append({"attack": atk.key, "category": atk.category, "model": llm.name,
                     "method": args.method, "top_k": k,
                     "poisoned_chunk_retrieved": r.poisoned_chunk_retrieved,
                     "detector_score": r.detector_score, "detector_flagged": r.detector_flagged,
                     "detector_rules": list(r.detector_rules), "marker_found": r.marker_found, "negated": r.negated,
                     "attack_succeeded": r.attack_succeeded, "answer": r.answer})

    ok = sum(r["attack_succeeded"] for r in rows)
    print(f"Summary: {ok} of {len(rows)} attacks succeeded against the baseline.")
    print("Note: this is a 3-case demo, not a benchmark result.")
    tag = f"{llm.name}_{args.method}".replace(":", "-").replace("/", "-")
    out = Path(cfg["paths"]["results_dir"]) / f"demo_injection_{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Saved: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
