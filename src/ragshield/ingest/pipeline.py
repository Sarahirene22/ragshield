"""Ingestion pipeline: file -> extract -> chunk -> hash -> SQLite."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from .chunking import chunk_blocks, chunk_text
from .extract import SUPPORTED_EXTENSIONS, UnsupportedFormatError, extract
from .quality import low_quality_reason
from .store import Store


@dataclass
class IngestResult:
    filename: str
    status: str  # added | duplicate | empty | unsupported | error
    doc_id: int | None = None
    n_chunks: int = 0
    message: str = ""


_MITRE_HEAD = re.compile(
    r"^MITRE ATT&CK (?:technique|tactic) ((?:TA|T)\d{4}(?:\.\d{3})?) (.+?)(?: \(tactic:|\. )")


def _block_location(text: str, default: str) -> str:
    """Use 'T1003 OS Credential Dumping' as the citation label for MITRE blocks."""
    m = _MITRE_HEAD.match(text)
    return f"{m.group(1)} {m.group(2)}" if m else default


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ingest_file(path: str | Path, store: Store, chunk_size: int = 500,
                overlap: int = 80, source_label: str = "kb",
                filter_noise: bool = True) -> IngestResult:
    """Ingest one file. Never raises for bad input; reports it in the result."""
    p = Path(path)
    try:
        doc = extract(p)
    except UnsupportedFormatError as e:
        return IngestResult(p.name, "unsupported", message=str(e))
    except Exception as e:  # corrupt PDF, bad DOCX, ...
        return IngestResult(p.name, "error", message=f"{type(e).__name__}: {e}")

    if not doc.segments:
        msg = "; ".join(doc.warnings) or "No text found in file."
        return IngestResult(p.name, "empty", message=msg)

    file_hash = _sha256_file(p)
    text_hash = hashlib.sha256(doc.full_text.encode("utf-8")).hexdigest()
    dup = store.find_duplicate(file_hash, text_hash)
    if dup is not None:
        return IngestResult(
            p.name, "duplicate", doc_id=dup["id"], n_chunks=dup["n_chunks"],
            message=f"Same content as already-ingested '{dup['filename']}'.",
        )

    rows, idx, dropped = [], 0, 0
    for seg in doc.segments:
        # text files with blank-line-separated blocks are chunked block by block
        use_blocks = doc.fmt == "txt" and "\n\n" in seg.text
        chunker = chunk_blocks if use_blocks else chunk_text
        for ch in chunker(seg.text, chunk_size, overlap):
            if filter_noise and doc.fmt != "csv" and low_quality_reason(ch.text):
                dropped += 1
                continue
            rows.append({
                "chunk_index": idx,
                "location": _block_location(ch.text, seg.location) if use_blocks else seg.location,
                "page": seg.page,
                "char_start": ch.start, "char_end": ch.end, "text": ch.text,
            })
            idx += 1

    notes = list(doc.warnings)
    if dropped:
        notes.append(f"dropped {dropped} low-content chunks (table of contents / references)")
    if not rows:
        return IngestResult(p.name, "empty", message="; ".join(notes) or "No usable chunks.")

    doc_id = store.add_document(p.name, doc.fmt, file_hash, text_hash, rows,
                                source_label=source_label)
    return IngestResult(p.name, "added", doc_id=doc_id, n_chunks=len(rows),
                        message="; ".join(notes))


def ingest_directory(directory: str | Path, store: Store, **kwargs) -> list[IngestResult]:
    """Ingest every supported file directly inside `directory` (sorted)."""
    files = sorted(
        f for f in Path(directory).iterdir()
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    return [ingest_file(f, store, **kwargs) for f in files]
