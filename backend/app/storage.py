"""SQLite storage module using Python's standard library sqlite3.

Stores document metadata and persists chunked texts so indices can be loaded/rebuilt quickly.
"""

from __future__ import annotations

import datetime
import json
import sqlite3
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "documents.db"


def get_db_connection() -> sqlite3.Connection:
    """Return a configured connection with row factory enabled."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Initialize database tables for documents and processed chunks."""
    with get_db_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                document_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                raw_text TEXT NOT NULL,
                pages_count INTEGER NOT NULL,
                chunks_count INTEGER NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                page INTEGER NOT NULL,
                heading TEXT,
                text TEXT NOT NULL,
                sentence_list_json TEXT NOT NULL,
                FOREIGN KEY (document_id) REFERENCES documents (document_id) ON DELETE CASCADE
            )
        """)

        conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(document_id)")
        conn.commit()


def save_document(
    document_id: str,
    name: str,
    raw_text: str,
    pages_count: int,
    chunks: list[dict[str, Any]],
) -> None:
    """Persist document metadata and all generated chunks."""
    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()

    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO documents (document_id, name, raw_text, pages_count, chunks_count, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (document_id, name, raw_text, pages_count, len(chunks), now_iso),
        )

        for idx, chunk in enumerate(chunks):
            conn.execute(
                """
                INSERT INTO chunks (chunk_id, document_id, chunk_index, page, heading, text, sentence_list_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    chunk["chunk_id"],
                    document_id,
                    idx,
                    chunk.get("page", 1),
                    chunk.get("heading", ""),
                    chunk["text"],
                    json.dumps(chunk.get("sentence_list", [])),
                ),
            )
        conn.commit()


def list_documents() -> list[dict[str, Any]]:
    """List all documents ordered by creation date descending."""
    with get_db_connection() as conn:
        cursor = conn.execute(
            "SELECT document_id, name, chunks_count AS chunks, created_at FROM documents ORDER BY created_at DESC"
        )
        return [dict(row) for row in cursor.fetchall()]


def get_document(document_id: str) -> dict[str, Any] | None:
    """Retrieve document metadata and raw text by document_id."""
    with get_db_connection() as conn:
        cursor = conn.execute(
            "SELECT * FROM documents WHERE document_id = ?", (document_id,)
        )
        row = cursor.fetchone()
        return dict(row) if row else None


def get_document_chunks(document_id: str) -> list[dict[str, Any]]:
    """Retrieve all chunks belonging to a document ordered by index."""
    with get_db_connection() as conn:
        cursor = conn.execute(
            "SELECT chunk_id, document_id, page, heading, text, sentence_list_json FROM chunks WHERE document_id = ? ORDER BY chunk_index ASC",
            (document_id,),
        )
        results: list[dict[str, Any]] = []
        for row in cursor.fetchall():
            results.append({
                "chunk_id": row["chunk_id"],
                "document_id": row["document_id"],
                "page": row["page"],
                "heading": row["heading"] or "",
                "text": row["text"],
                "sentence_list": json.loads(row["sentence_list_json"]),
            })
        return results


def delete_document(document_id: str) -> bool:
    """Delete a document and its chunks from storage."""
    with get_db_connection() as conn:
        cursor = conn.execute("DELETE FROM documents WHERE document_id = ?", (document_id,))
        conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
        conn.commit()
        return cursor.rowcount > 0
