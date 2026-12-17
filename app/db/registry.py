"""SQLite-backed document metadata registry with thread-safe WAL access."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from threading import RLock

from app.models.schemas import DocumentRecord


class DocumentRegistry:
    """Persistent store for ingested document metadata and deduplication."""

    def __init__(self, db_path: Path | str) -> None:
        self._db_path = str(db_path)
        self._lock = RLock()
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            if self._db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL;")
                self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    file_size_bytes INTEGER NOT NULL,
                    page_count INTEGER NOT NULL,
                    extracted_pages INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    namespace TEXT NOT NULL DEFAULT 'default',
                    tags_json TEXT NOT NULL DEFAULT '{}',
                    status TEXT NOT NULL DEFAULT 'indexed',
                    warnings_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_documents_sha256_ns
                ON documents (sha256, namespace);
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_documents_namespace
                ON documents (namespace, updated_at DESC);
                """
            )
            self._conn.commit()

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> DocumentRecord:
        return DocumentRecord(
            document_id=row["document_id"],
            filename=row["filename"],
            sha256=row["sha256"],
            file_size_bytes=row["file_size_bytes"],
            page_count=row["page_count"],
            extracted_pages=row["extracted_pages"],
            chunk_count=row["chunk_count"],
            namespace=row["namespace"],
            tags=json.loads(row["tags_json"]),
            status=row["status"],
            warnings=json.loads(row["warnings_json"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    def upsert_document(self, record: DocumentRecord) -> DocumentRecord:
        """Insert or update a document metadata record."""
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO documents (
                    document_id, filename, sha256, file_size_bytes,
                    page_count, extracted_pages, chunk_count,
                    namespace, tags_json, status, warnings_json,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(document_id) DO UPDATE SET
                    filename = excluded.filename,
                    sha256 = excluded.sha256,
                    file_size_bytes = excluded.file_size_bytes,
                    page_count = excluded.page_count,
                    extracted_pages = excluded.extracted_pages,
                    chunk_count = excluded.chunk_count,
                    namespace = excluded.namespace,
                    tags_json = excluded.tags_json,
                    status = excluded.status,
                    warnings_json = excluded.warnings_json,
                    updated_at = excluded.updated_at;
                """,
                (
                    record.document_id,
                    record.filename,
                    record.sha256,
                    record.file_size_bytes,
                    record.page_count,
                    record.extracted_pages,
                    record.chunk_count,
                    record.namespace,
                    json.dumps(record.tags, sort_keys=True),
                    record.status,
                    json.dumps(record.warnings),
                    record.created_at.isoformat(),
                    record.updated_at.isoformat(),
                ),
            )
            self._conn.commit()
        return record

    def get_by_id(self, document_id: str) -> DocumentRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM documents WHERE document_id = ?;",
                (document_id,),
            ).fetchone()
            return self._row_to_record(row) if row else None

    def get_by_sha256(self, sha256: str, namespace: str = "default") -> DocumentRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM documents WHERE sha256 = ? AND namespace = ? LIMIT 1;",
                (sha256, namespace),
            ).fetchone()
            return self._row_to_record(row) if row else None

    def list_documents(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        namespace: str | None = None,
        filename: str | None = None,
    ) -> tuple[list[DocumentRecord], int]:
        clauses: list[str] = []
        params: list[object] = []
        if namespace:
            clauses.append("namespace = ?")
            params.append(namespace)
        if filename:
            clauses.append("filename LIKE ?")
            params.append(f"%{filename}%")

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            total_row = self._conn.execute(
                f"SELECT COUNT(*) AS cnt FROM documents {where_sql};",
                params,
            ).fetchone()
            total = int(total_row["cnt"]) if total_row else 0
            rows = self._conn.execute(
                f"""
                SELECT * FROM documents {where_sql}
                ORDER BY updated_at DESC
                LIMIT ? OFFSET ?;
                """,
                [*params, limit, offset],
            ).fetchall()
            return [self._row_to_record(row) for row in rows], total

    def delete_document(self, document_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM documents WHERE document_id = ?;",
                (document_id,),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def count_documents(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS cnt FROM documents;").fetchone()
            return int(row["cnt"]) if row else 0

    def ping(self) -> bool:
        try:
            with self._lock:
                self._conn.execute("SELECT 1;").fetchone()
            return True
        except sqlite3.Error:
            return False

    def close(self) -> None:
        with self._lock:
            self._conn.close()
