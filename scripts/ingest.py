"""Ingest documents into the local SQLite store.

Examples:
  python scripts/ingest.py data/kb_pdfs            # whole folder
  python scripts/ingest.py my_file.pdf notes.docx  # specific files
  python scripts/ingest.py --list                  # show what is stored
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ragshield.config import load_config
from ragshield.ingest.pipeline import ingest_directory, ingest_file
from ragshield.ingest.store import Store


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", help="files or folders to ingest")
    ap.add_argument("--list", action="store_true", help="list stored documents")
    ap.add_argument("--db", help="override the SQLite path from the config")
    ap.add_argument("--keep-noise", action="store_true",
                    help="keep table-of-contents and reference-list chunks")
    args = ap.parse_args()

    cfg = load_config()
    db_path = args.db or cfg["paths"]["db_path"]
    store = Store(db_path)
    r = cfg["retrieval"]

    if args.list or not args.paths:
        docs = store.list_documents()
        print(f"Database: {db_path}")
        for d in docs:
            print(f"  [{d['id']}] {d['filename']}  ({d['fmt']}, {d['n_chunks']} chunks)")
        print(f"{len(docs)} documents, {store.count_chunks()} chunks")
        return 0

    results = []
    for raw in args.paths:
        p = Path(raw)
        if p.is_dir():
            results += ingest_directory(p, store, chunk_size=r["chunk_size"],
                                        overlap=r["chunk_overlap"],
                                       filter_noise=not args.keep_noise)
        elif p.is_file():
            results.append(ingest_file(p, store, chunk_size=r["chunk_size"],
                                       overlap=r["chunk_overlap"],
                                       filter_noise=not args.keep_noise))
        else:
            print(f"NOT FOUND  {raw}")
    for res in results:
        extra = f"  {res.message}" if res.message else ""
        print(f"{res.status.upper():<11}{res.filename}  chunks={res.n_chunks}{extra}")
    added = sum(r_.status == "added" for r_ in results)
    print(f"Done: {added} added, {len(results) - added} skipped/failed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
