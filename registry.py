import json
import re
import sqlite3
from datetime import datetime, timezone
from typing import Optional

VALID_STATUSES = {
    "pending",
    "downloaded",
    "converted",
    "parsed",
    "shadowed",
    "complete",
    "failed",
}

_INVALID_CHARS = re.compile(r"[^a-zA-Z0-9._-]")
_TRAILING_NON_ALNUM = re.compile(r"[^a-zA-Z0-9]+$")


def sanitize_collection_name(paper_id: str) -> str:
    """Derive a valid Chroma collection name from an arXiv id.

    Chroma requires names to match [a-zA-Z0-9._-], start/end alphanumeric,
    3-512 chars. Prefixing with "paper_" guarantees a valid start character
    and minimum length regardless of the paper_id's shape (e.g. old-style
    arXiv ids like "hep-th/9901001" contain a "/").
    """
    sanitized = _INVALID_CHARS.sub("_", paper_id)
    # Strip trailing non-alphanumeric characters to guarantee valid ending
    result = f"paper_{sanitized}"[:512]
    result = _TRAILING_NON_ALNUM.sub("", result)
    return result


class PaperRegistry:
    def __init__(self, db_path: str = "registry.db"):
        self.db_path = db_path
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS papers (
                        paper_id        TEXT PRIMARY KEY,
                        status          TEXT NOT NULL,
                        collection_name TEXT NOT NULL UNIQUE,
                        chunk_counts    TEXT,
                        error_message   TEXT,
                        created_at      TEXT NOT NULL,
                        updated_at      TEXT NOT NULL
                    )
                    """
                )
        finally:
            conn.close()

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict:
        record = dict(row)
        record["chunk_counts"] = (
            json.loads(record["chunk_counts"]) if record["chunk_counts"] else None
        )
        return record

    def get(self, paper_id: str) -> Optional[dict]:
        conn = self._connect()
        try:
            with conn:
                row = conn.execute(
                    "SELECT * FROM papers WHERE paper_id = ?", (paper_id,)
                ).fetchone()
                return self._row_to_dict(row) if row else None
        finally:
            conn.close()

    def upsert_status(
        self,
        paper_id: str,
        status: str,
        error_message: Optional[str] = None,
        chunk_counts: Optional[dict] = None,
    ) -> None:
        if status not in VALID_STATUSES:
            raise ValueError(f"Invalid status: {status!r}")

        now = datetime.now(timezone.utc).isoformat()
        existing = self.get(paper_id)
        chunk_counts_json = (
            json.dumps(chunk_counts)
            if chunk_counts is not None
            else (json.dumps(existing["chunk_counts"]) if existing and existing["chunk_counts"] else None)
        )

        conn = self._connect()
        try:
            with conn:
                if existing:
                    conn.execute(
                        "UPDATE papers SET status = ?, error_message = ?, chunk_counts = ?, updated_at = ? "
                        "WHERE paper_id = ?",
                        (status, error_message, chunk_counts_json, now, paper_id),
                    )
                else:
                    collection_name = sanitize_collection_name(paper_id)
                    conn.execute(
                        "INSERT INTO papers "
                        "(paper_id, status, collection_name, chunk_counts, error_message, created_at, updated_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (paper_id, status, collection_name, chunk_counts_json, error_message, now, now),
                    )
        finally:
            conn.close()

    def list_complete(self) -> list[str]:
        conn = self._connect()
        try:
            with conn:
                rows = conn.execute(
                    "SELECT paper_id FROM papers WHERE status = 'complete'"
                ).fetchall()
                return [row["paper_id"] for row in rows]
        finally:
            conn.close()

    def list_all(self) -> list[dict]:
        conn = self._connect()
        try:
            with conn:
                rows = conn.execute("SELECT * FROM papers ORDER BY created_at").fetchall()
                return [self._row_to_dict(row) for row in rows]
        finally:
            conn.close()
