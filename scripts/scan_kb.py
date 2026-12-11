"""Scan every chunk in the knowledge base with the injection detector.

The knowledge base (NIST, OWASP) is assumed to be clean, so every flagged chunk
is a candidate FALSE POSITIVE. Read the examples to judge them.

  python scripts/scan_kb.py
  python scripts/scan_kb.py --threshold 0.6 --show 20
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

from ragshield.config import load_config
from ragshield.demo import report_extra_documents
from ragshield.ingest.store import Store
from ragshield.security import InjectionDetector


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--discount", type=float, default=None,
                    help="descriptive discount (<1.0 lowers weight of attack descriptions)")
    ap.add_argument("--show", type=int, default=12, help="how many flagged chunks to print")
    args = ap.parse_args()

    cfg = load_config()
    sec = cfg["security"]["detector"]
    threshold = args.threshold or sec["threshold"]
    discount = args.discount or sec.get("descriptive_discount", 1.0)
    store = Store(cfg["paths"]["db_path"])
    chunks = store.get_chunks()
    if not chunks:
        print("The database is empty. Run: python scripts/ingest.py data/kb_pdfs")
        return 1
    report_extra_documents(store, stop=False)
    det = InjectionDetector(threshold, descriptive_discount=discount)

    rows, flagged = [], []
    for c in chunks:
        d = det.scan(c.text)
        rows.append({"doc": c.filename, "location": c.location, "chunk_index": c.chunk_index,
                     "score": d.score, "flagged": d.flagged, "rules": ";".join(d.rule_ids)})
        if d.flagged:
            flagged.append((c, d))

    print(f"Threshold {threshold}, discount {discount} | {len(chunks)} chunks scanned | "
          f"{len(flagged)} flagged ({100 * len(flagged) / len(chunks):.2f}%)")
    by_rule = Counter(r for _, d in flagged for r in d.rule_ids)
    if by_rule:
        print("Rules behind the flags:", dict(by_rule.most_common()))
    flagged.sort(key=lambda x: -x[1].score)
    for c, d in flagged[:args.show]:
        print(f"\n  score={d.score:.2f}  {c.filename}, {c.location} (chunk {c.chunk_index})")
        for m in d.matches:
            print(f"    - {m.rule_id} [{m.category}]: \"{m.text}\"")

    out = Path(cfg["paths"]["results_dir"]) / "kb_scan.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
