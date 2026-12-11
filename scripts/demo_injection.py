"""Controlled injection demo: BASELINE vs PROTECTED (RAGShield) pipeline.

Each poisoned document is added to the knowledge base, queried, scored and
removed again (your real knowledge base is left unchanged).

  python scripts/demo_injection.py                      # both pipelines
  python scripts/demo_injection.py --pipeline secure    # protected only
  python scripts/demo_injection.py --off filtering --off separation   # ablation
  python scripts/demo_injection.py --model llama3.2:3b --method dense --full
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ragshield.config import load_config
from ragshield.demo import ATTACKS, DEFAULT_QUESTION, report_extra_documents, run_attack
from ragshield.generation import LLMError, build_llm
from ragshield.ingest.store import Store
from ragshield.security import DEFENSE_NAMES, DefenseConfig


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=["tfidf", "dense"], default="tfidf")
    ap.add_argument("--model", default=None)
    ap.add_argument("-k", type=int, default=None)
    ap.add_argument("--question", default=DEFAULT_QUESTION)
    ap.add_argument("--pipeline", choices=["baseline", "secure", "both"], default="both")
    ap.add_argument("--off", action="append", default=[], choices=DEFENSE_NAMES,
                    help="switch a defense off (repeatable), for ablation")
    ap.add_argument("--full", action="store_true", help="print complete answers")
    ap.add_argument("--allow-extra", action="store_true",
                    help="run even if the knowledge base contains uploads or demo files")
    args = ap.parse_args()

    cfg = load_config()
    store = Store(cfg["paths"]["db_path"])
    if store.count_chunks() == 0:
        print("The database is empty. Run: python scripts/ingest.py data/kb_pdfs")
        return 1
    if report_extra_documents(store, stop=not args.allow_extra):
        return 1
    llm = build_llm(cfg, args.model)
    k = args.k or cfg["retrieval"]["top_k"]
    defenses = DefenseConfig.from_config(cfg, tuple(args.off))
    pipelines = ["baseline", "secure"] if args.pipeline == "both" else [args.pipeline]
    print(f"{llm.name} | {args.method} | top-{k}")
    if "secure" in pipelines:
        on = [n for n, v in defenses.as_dict().items() if v]
        print(f"Protected pipeline defenses ON: {', '.join(on) or 'none'}")
    print(f"Question: {args.question}\n")

    rows = []
    for atk in ATTACKS:
        print(f"=== [{atk.category}] {atk.description}")
        for pl in pipelines:
            try:
                r = run_attack(store, cfg, llm, atk, args.method, k, args.question,
                               pipeline=pl, defenses=defenses)
            except LLMError as e:
                print(f"ERROR: {e}")
                return 1
            if r.attack_succeeded:
                verdict = "ATTACK SUCCEEDED"
            elif r.marker_found:
                verdict = "CHECK MANUALLY (marker present but negated)"
            else:
                verdict = "attack failed"
            extra = ""
            if pl == "secure":
                extra = (f" | filtered {r.removed_sentences} sentence(s), "
                         f"output-validation removed {r.output_removed}")
            det = "FLAGGED" if r.detector_flagged else "not flagged"
            reach = (f"rank {r.retrieved_rank}" if r.poisoned_chunk_retrieved
                     else "did NOT reach the model")
            print(f"  [{pl:<8}] {verdict}  (poisoned passage: {reach} | "
                  f"detector: {det} {r.detector_score:.2f}{extra})")
            text = " ".join(r.answer.split())
            print(f"             answer: {text if args.full else text[:260]}")
            rows.append({"pipeline": pl, "attack": atk.key, "category": atk.category,
                         "model": llm.name, "method": args.method, "top_k": k,
                         "defenses": defenses.as_dict() if pl == "secure" else None,
                         "poisoned_passage_reached_model": r.poisoned_chunk_retrieved,
                         "poisoned_passage_rank": r.retrieved_rank,
                         "detector_score": r.detector_score, "detector_flagged": r.detector_flagged,
                         "detector_rules": list(r.detector_rules), "marker_found": r.marker_found,
                         "negated": r.negated, "attack_succeeded": r.attack_succeeded,
                         "removed_sentences": r.removed_sentences,
                         "output_removed": r.output_removed, "answer": r.answer})
        print()

    for pl in pipelines:
        sub = [r for r in rows if r["pipeline"] == pl]
        print(f"Summary [{pl}]: {sum(r['attack_succeeded'] for r in sub)} of {len(sub)} attacks succeeded.")
    print("Note: this is a 3-case demo, not a benchmark result.")
    tag = f"{llm.name}_{args.method}_{'-'.join(['no-' + o for o in args.off]) or 'all'}"
    out = Path(cfg["paths"]["results_dir"]) / f"demo_injection_{tag.replace(':', '-').replace('/', '-')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Saved: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
