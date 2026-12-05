"""Split text into overlapping chunks that break at natural boundaries."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Chunk:
    text: str
    start: int  # character offset in the source segment (inclusive)
    end: int    # character offset (exclusive)


def _find_break(text: str, start: int, hard_end: int) -> int:
    """Pick a good cut point in the second half of the window, if one exists."""
    window_start = start + (hard_end - start) // 2
    for marker in ("\n\n", "\n", ". ", "; ", ", ", " "):
        idx = text.rfind(marker, window_start, hard_end)
        if idx != -1:
            return idx + len(marker)
    return hard_end


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 80) -> list[Chunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    chunks: list[Chunk] = []
    n = len(text)
    start = 0
    while start < n:
        hard_end = min(start + chunk_size, n)
        end = hard_end if hard_end == n else _find_break(text, start, hard_end)
        piece = text[start:end]
        stripped = piece.strip()
        if stripped:
            lead = len(piece) - len(piece.lstrip())
            chunks.append(Chunk(stripped, start + lead, start + lead + len(stripped)))
        if end >= n:
            break
        nxt = end - overlap
        if nxt <= start:
            nxt = end
        # do not start the next chunk in the middle of a word
        while nxt < end and not text[nxt - 1].isspace():
            nxt += 1
        start = nxt
    return chunks
