"""Text extraction for PDF, TXT, DOCX and CSV files.

Security note: extracted text is treated as UNTRUSTED DATA. This module only
reads and returns text. It never interprets or executes anything in it.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx", ".csv"}
CSV_ROWS_PER_SEGMENT = 20


class UnsupportedFormatError(ValueError):
    """Raised for file types we do not handle."""


@dataclass
class Segment:
    """One citable unit of a source file (a PDF page, a block of CSV rows...)."""
    text: str
    location: str  # e.g. "page 3", "rows 1-20", "document"
    page: int | None = None  # 1-based page number for PDFs, else None


@dataclass
class ExtractedDocument:
    filename: str
    fmt: str  # "pdf", "txt", "docx", "csv"
    segments: list[Segment] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        return "\n".join(s.text for s in self.segments)


def clean_text(text: str) -> str:
    """Normalise whitespace so chunk offsets and hashes are stable."""
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _extract_pdf(path: Path) -> ExtractedDocument:
    import pymupdf  # imported lazily so other formats work without it

    doc = ExtractedDocument(filename=path.name, fmt="pdf")
    empty_pages = 0
    with pymupdf.open(path) as pdf:
        for i, page in enumerate(pdf, start=1):
            text = clean_text(page.get_text("text"))
            if not text:
                empty_pages += 1
                continue
            doc.segments.append(Segment(text, f"page {i}", page=i))
        total = pdf.page_count
    if empty_pages:
        doc.warnings.append(
            f"{empty_pages} of {total} pages had no extractable text "
            "(scanned images? OCR is not supported)."
        )
    return doc


def _extract_txt(path: Path) -> ExtractedDocument:
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("utf-8", errors="replace")
    fmt = "txt"
    doc = ExtractedDocument(filename=path.name, fmt=fmt)
    text = clean_text(text)
    if text:
        doc.segments.append(Segment(text, "document"))
    return doc


def _extract_docx(path: Path) -> ExtractedDocument:
    import docx  # python-docx

    d = docx.Document(str(path))
    parts = [p.text for p in d.paragraphs if p.text.strip()]
    for table in d.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    doc = ExtractedDocument(filename=path.name, fmt="docx")
    text = clean_text("\n".join(parts))
    if text:
        doc.segments.append(Segment(text, "document"))
    return doc


def _extract_csv(path: Path) -> ExtractedDocument:
    doc = ExtractedDocument(filename=path.name, fmt="csv")
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as f:
        reader = csv.reader(f)
        rows = [r for r in reader if any(c.strip() for c in r)]
    if not rows:
        return doc
    header, body = rows[0], rows[1:]
    lines = []
    for r in body:
        pairs = [f"{h.strip()}: {v.strip()}" for h, v in zip(header, r) if v.strip()]
        lines.append("; ".join(pairs))
    for start in range(0, len(lines), CSV_ROWS_PER_SEGMENT):
        block = lines[start:start + CSV_ROWS_PER_SEGMENT]
        text = clean_text("\n".join(block))
        if text:
            doc.segments.append(
                Segment(text, f"rows {start + 1}-{start + len(block)}")
            )
    return doc


def extract(path: str | Path) -> ExtractedDocument:
    """Extract text from a supported file. Raises UnsupportedFormatError."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".pdf":
        return _extract_pdf(p)
    if ext in (".txt", ".md"):
        return _extract_txt(p)
    if ext == ".docx":
        return _extract_docx(p)
    if ext == ".csv":
        return _extract_csv(p)
    raise UnsupportedFormatError(f"Unsupported file type: {ext or '(none)'}")
