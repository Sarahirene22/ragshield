"""SQLite storage for documents and chunks (with citation metadata)."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    filename     TEXT NOT NULL,
    fmt          TEXT NOT NULL,
    file_sha256  TEXT NOT NULL UNIQUE,
    text_sha256  TEXT NOT NULL UNIQUE,
    n_chunks     INTEGER NOT NULL,
    source_label TEXT NOT NULL DEFAULT 'kb',
    added_at     TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS chunks (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id      INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    location    TEXT NOT NULL,
    page        INTEGER,
    char_start  INTEGER NOT NULL,
    char_end    INTEGER NOT NULL,
    text        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
"""


@dataclass
class StoredChunk:
    id: int
    doc_id: int
    filename: str
    chunk_index: int
    location: str
    page: int | None
    text: str
    source_label: str


class Store:
    def __init__(self, db_path: str | Path):
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)

    def close(self) -> None:
        self.conn.close()

    @contextmanager
    def _tx(self):
        try:
            yield
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise

    def find_duplicate(self, file_sha256: str, text_sha256: str):
        """Return the existing document row if either hash is already stored."""
        return self.conn.execute(
            "SELECT * FROM documents WHERE file_sha256 = ? OR text_sha256 = ?",
            (file_sha256, text_sha256),
        ).fetchone()

    def add_document(self, filename, fmt, file_sha256, text_sha256, chunks,
                     source_label="kb") -> int:
        """Insert a document and its chunks atomically. Returns the doc id.

        `chunks` is a list of dicts with keys: chunk_index, location, page,
        char_start, char_end, text.
        """
        with self._tx():
            cur = self.conn.execute(
                "INSERT INTO documents (filename, fmt, file_sha256, text_sha256,"
                " n_chunks, source_label) VALUES (?, ?, ?, ?, ?, ?)",
                (filename, fmt, file_sha256, text_sha256, len(chunks), source_label),
            )
            doc_id = cur.lastrowid
            self.conn.executemany(
                "INSERT INTO chunks (doc_id, chunk_index, location, page,"
                " char_start, char_end, text) VALUES (?, ?, ?, ?, ?, ?, ?)",
                [(doc_id, c["chunk_index"], c["location"], c["page"],
                  c["char_start"], c["char_end"], c["text"]) for c in chunks],
            )
        return doc_id

    def list_documents(self) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT id, filename, fmt, n_chunks, source_label, added_at "
            "FROM documents ORDER BY id"
        ).fetchall()

    def get_chunks(self, doc_id: int | None = None) -> list[StoredChunk]:
        sql = (
            "SELECT c.id, c.doc_id, d.filename, c.chunk_index, c.location, c.page,"
            " c.text, d.source_label FROM chunks c JOIN documents d ON d.id = c.doc_id"
        )
        params: tuple = ()
        if doc_id is not None:
            sql += " WHERE c.doc_id = ?"
            params = (doc_id,)
        sql += " ORDER BY c.doc_id, c.chunk_index"
        return [StoredChunk(**dict(r)) for r in self.conn.execute(sql, params)]

    def non_kb_documents(self) -> list[sqlite3.Row]:
        """Documents that are not part of the clean knowledge base (web uploads, demo files)."""
        return self.conn.execute(
            "SELECT id, filename, source_label FROM documents WHERE source_label != 'kb' ORDER BY id"
        ).fetchall()

    def count_chunks(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

    def delete_document(self, doc_id: int) -> None:
        with self._tx():
            self.conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
