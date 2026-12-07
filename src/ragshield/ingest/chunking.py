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


def chunk_blocks(text: str, chunk_size: int = 500, overlap: int = 80) -> list[Chunk]:
    """Chunk text made of blank-line-separated blocks without cutting a block in half.

    Consecutive blocks are packed together while they fit in `chunk_size`; a block that
    is larger than `chunk_size` on its own falls back to normal overlapping chunking.
    Used for structured text such as the MITRE ATT&CK file (one block per technique)."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    blocks, pos = [], 0
    for raw in text.split("\n\n"):
        stripped = raw.strip()
        if stripped:
            start = text.index(stripped, pos)
            blocks.append((start, start + len(stripped)))
            pos = start + len(stripped)
    chunks: list[Chunk] = []
    cur_start = cur_end = None
    for start, end in blocks:
        if end - start > chunk_size:
            if cur_start is not None:
                chunks.append(Chunk(text[cur_start:cur_end], cur_start, cur_end))
                cur_start = cur_end = None
            for c in chunk_text(text[start:end], chunk_size, overlap):
                chunks.append(Chunk(c.text, start + c.start, start + c.end))
        elif cur_start is None:
            cur_start, cur_end = start, end
        elif end - cur_start <= chunk_size:
            cur_end = end
        else:
            chunks.append(Chunk(text[cur_start:cur_end], cur_start, cur_end))
            cur_start, cur_end = start, end
    if cur_start is not None:
        chunks.append(Chunk(text[cur_start:cur_end], cur_start, cur_end))
    return chunks
