"""Download MITRE ATT&CK (Enterprise) and write a text file for the knowledge base.

  python scripts/fetch_mitre.py
  python scripts/ingest.py data/kb_pdfs        # then ingest it like the other documents

The big JSON download is cached in data/raw/ (use --refresh to download again).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import requests

from ragshield.config import PROJECT_ROOT, load_config
from ragshield.mitre import STIX_URL, build_kb_text


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true", help="download again even if cached")
    args = ap.parse_args()

    cfg = load_config()
    raw = Path(PROJECT_ROOT) / "data" / "raw" / "enterprise-attack.json"
    out = Path(cfg["paths"]["kb_pdfs_dir"]) / "mitre_attack_enterprise.txt"

    if args.refresh or not raw.exists():
        print(f"Downloading {STIX_URL} (about 55 MB)...")
        try:
            resp = requests.get(STIX_URL, timeout=120)
            resp.raise_for_status()
        except requests.RequestException as e:
            print(f"ERROR: download failed: {type(e).__name__}: {e}")
            return 1
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_bytes(resp.content)
    bundle = json.loads(raw.read_text(encoding="utf-8"))
    text, counts = build_kb_text(bundle)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"ATT&CK Enterprise v{counts['version']}: {counts['tactics']} tactics, "
          f"{counts['techniques']} techniques")
    print(f"Wrote {out} ({len(text) / 1024:.0f} KB)")
    print("Next: python scripts/ingest.py data/kb_pdfs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
