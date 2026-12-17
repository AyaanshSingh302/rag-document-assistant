"""PDF validation, text extraction, deduplication, chunking, and Qdrant indexing service."""

from __future__ import annotations

import hashlib
import io
import logging
import re
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from langchain_core.embeddings import Embeddings
from pypdf import PdfReader

from app.core.config import Settings
from app.core.exceptions import (
    DocumentNotFoundError,
    DocumentValidationError,
    DuplicateDocumentError,
    FileTooLargeError,
    UpstreamLLMError,
)
from app.core.metrics import MetricsRegistry
from app.db.registry import DocumentRegistry
from app.db.vector_store import QdrantVectorRepository
from app.models.schemas import (
    ChunkListResponse,
    DedupPolicy,
    DocumentListResponse,
    DocumentRecord,
    IngestResultItem,
)
from app.rag.chunker import ExtractedPage, PDFChunker
from app.rag.embeddings import SparseBM25Vectorizer

logger = logging.getLogger(__name__)

_DEHYPHENATE_RE = re.compile(r"([A-Za-z])-\n([a-z])")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def clean_pdf_text(raw: str) -> str:
    """Normalize extracted PDF text while preserving paragraph boundaries."""
    text = raw.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = _DEHYPHENATE_RE.sub(r"\1\2", text)
    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    joined = "\n".join(lines)
    joined = _MULTI_NEWLINE_RE.sub("\n\n", joined)
    return joined.strip()


def sanitize_filename(filename: str | None) -> str:
    """Strip directory components and ensure a clean PDF filename."""
    name = Path(filename or "document.pdf").name.strip()
    name = re.sub(r"[^\w.\- ()]", "_", name)
    return name or "document.pdf"


class IngestionService:
    """Orchestrates PDF parsing, chunking, embedding, deduplication, and deletion."""

    def __init__(
        self,
        *,
        settings: Settings,
        registry: DocumentRegistry,
        vector_store: QdrantVectorRepository,
        dense_embeddings: Embeddings,
        sparse_vectorizer: SparseBM25Vectorizer,
        chunker: PDFChunker,
        metrics: MetricsRegistry,
    ) -> None:
        self._settings = settings
        self._registry = registry
        self._vector_store = vector_store
        self._dense_embeddings = dense_embeddings
        self._sparse_vectorizer = sparse_vectorizer
        self._chunker = chunker
        self._metrics = metrics

    def _validate_and_parse_pdf(
        self,
        content: bytes,
        filename: str,
    ) -> tuple[list[ExtractedPage], int, list[str]]:
        if not content:
            raise DocumentValidationError(f"Uploaded file '{filename}' is empty.")

        if len(content) > self._settings.max_file_size_bytes:
            raise FileTooLargeError(
                (
                    f"File '{filename}' ({len(content)} bytes) exceeds max allowed size of "
                    f"{self._settings.max_file_size_mb} MB."
                ),
                details={
                    "filename": filename,
                    "size_bytes": len(content),
                    "max_bytes": self._settings.max_file_size_bytes,
                },
            )

        if b"%PDF-" not in content[:1024]:
            raise DocumentValidationError(
                f"File '{filename}' does not appear to be a valid PDF (missing %PDF- signature).",
                details={"filename": filename},
            )

        try:
            reader = PdfReader(io.BytesIO(content))
            if reader.is_encrypted:
                try:
                    decrypt_status = reader.decrypt("")
                except Exception as exc:
                    raise DocumentValidationError(
                        f"PDF '{filename}' is password-protected and cannot be decrypted.",
                        details={"filename": filename},
                    ) from exc
                if not decrypt_status:
                    raise DocumentValidationError(
                        f"PDF '{filename}' is password-protected and cannot be decrypted.",
                        details={"filename": filename},
                    )
            total_pages = len(reader.pages)
        except DocumentValidationError:
            raise
        except Exception as exc:
            raise DocumentValidationError(
                f"Failed to parse PDF '{filename}': {exc}",
                details={"filename": filename},
            ) from exc

        if total_pages == 0:
            raise DocumentValidationError(
                f"PDF '{filename}' contains zero pages.",
                details={"filename": filename},
            )

        pages: list[ExtractedPage] = []
        empty_page_numbers: list[int] = []
        for idx, page in enumerate(reader.pages, start=1):
            try:
                raw_text = page.extract_text() or ""
            except Exception:
                raw_text = ""
            cleaned = clean_pdf_text(raw_text)
            if cleaned:
                pages.append(ExtractedPage(page_number=idx, text=cleaned))
            else:
                empty_page_numbers.append(idx)

        if not pages:
            raise DocumentValidationError(
                (
                    f"PDF '{filename}' contains no extractable text across {total_pages} page(s) "
                    "(it may be scanned/image-only without an OCR text layer)."
                ),
                details={"filename": filename, "page_count": total_pages},
            )

        warnings: list[str] = []
        if empty_page_numbers:
            warnings.append(
                f"Skipped {len(empty_page_numbers)} page(s) with no extractable text: {empty_page_numbers}"
            )
        return pages, total_pages, warnings

    def ingest_pdf_bytes(
        self,
        content: bytes,
        *,
        filename: str,
        namespace: str = "default",
        tags: dict[str, str] | None = None,
        dedup_policy: DedupPolicy | None = None,
    ) -> IngestResultItem:
        """Validate, parse, chunk, embed, and store a single PDF document."""
        started = time.perf_counter()
        safe_name = sanitize_filename(filename)
        safe_namespace = (namespace or "default").strip() or "default"
        safe_tags = {str(k).strip(): str(v).strip() for k, v in (tags or {}).items() if str(k).strip()}
        policy: DedupPolicy = dedup_policy or self._settings.default_dedup_policy

        sha256 = hashlib.sha256(content).hexdigest()
        existing = self._registry.get_by_sha256(sha256, namespace=safe_namespace)

        if existing is not None:
            if policy == "skip":
                self._metrics.record_ingestion("skipped_duplicate", 0)
                return IngestResultItem(
                    document_id=existing.document_id,
                    filename=existing.filename,
                    sha256=sha256,
                    status="skipped_duplicate",
                    page_count=existing.page_count,
                    extracted_pages=existing.extracted_pages,
                    chunk_count=existing.chunk_count,
                    namespace=existing.namespace,
                    tags=existing.tags,
                    warnings=["Skipped re-ingestion: identical PDF SHA-256 already indexed in namespace."],
                    duration_ms=round((time.perf_counter() - started) * 1000, 2),
                )
            if policy == "error":
                raise DuplicateDocumentError(
                    f"PDF '{safe_name}' (sha256={sha256[:12]}...) is already indexed in namespace '{safe_namespace}'.",
                    details={"existing_document_id": existing.document_id, "sha256": sha256},
                )

        pages, total_pages, warnings = self._validate_and_parse_pdf(content, safe_name)

        now = datetime.now(UTC)
        document_id = existing.document_id if existing is not None else str(uuid.uuid4())
        created_at = existing.created_at if existing is not None else now

        chunks = self._chunker.chunk_pages(
            pages,
            document_id=document_id,
            filename=safe_name,
            sha256=sha256,
            namespace=safe_namespace,
            tags=safe_tags,
        )
        if not chunks:
            raise DocumentValidationError(
                f"PDF '{safe_name}' produced zero valid text chunks after filtering.",
                details={"filename": safe_name},
            )

        texts = [doc.page_content for doc in chunks]
        try:
            dense_vectors = self._embed_in_batches(texts, batch_size=64)
        except Exception as exc:
            raise UpstreamLLMError(f"Embedding generation failed during ingestion: {exc}") from exc

        sparse_vectors = self._sparse_vectorizer.encode_batch(texts)

        if existing is not None and policy == "overwrite":
            self._vector_store.delete_document(existing.document_id)

        indexed_count = self._vector_store.upsert_chunks(chunks, dense_vectors, sparse_vectors)

        record = DocumentRecord(
            document_id=document_id,
            filename=safe_name,
            sha256=sha256,
            file_size_bytes=len(content),
            page_count=total_pages,
            extracted_pages=len(pages),
            chunk_count=indexed_count,
            namespace=safe_namespace,
            tags=safe_tags,
            status="indexed",
            warnings=warnings,
            created_at=created_at,
            updated_at=now,
        )
        self._registry.upsert_document(record)

        outcome_status: str = "overwritten" if existing is not None else "indexed"
        self._metrics.record_ingestion(outcome_status, indexed_count)
        duration_ms = round((time.perf_counter() - started) * 1000, 2)

        logger.info(
            "Ingested PDF document",
            extra={
                "document_id": document_id,
                "filename": safe_name,
                "status": outcome_status,
                "pages": total_pages,
                "chunks": indexed_count,
                "duration_ms": duration_ms,
            },
        )
        return IngestResultItem(
            document_id=document_id,
            filename=safe_name,
            sha256=sha256,
            status="overwritten" if existing is not None else "indexed",
            page_count=total_pages,
            extracted_pages=len(pages),
            chunk_count=indexed_count,
            namespace=safe_namespace,
            tags=safe_tags,
            warnings=warnings,
            duration_ms=duration_ms,
        )

    def _embed_in_batches(self, texts: list[str], batch_size: int = 64) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            vectors.extend(self._dense_embeddings.embed_documents(batch))
        return vectors

    def list_documents(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        namespace: str | None = None,
        filename: str | None = None,
    ) -> DocumentListResponse:
        docs, total = self._registry.list_documents(
            limit=limit,
            offset=offset,
            namespace=namespace,
            filename=filename,
        )
        return DocumentListResponse(total=total, limit=limit, offset=offset, documents=docs)

    def get_document(self, document_id: str) -> DocumentRecord:
        doc = self._registry.get_by_id(document_id)
        if doc is None:
            raise DocumentNotFoundError(document_id)
        return doc

    def list_document_chunks(
        self,
        document_id: str,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> ChunkListResponse:
        doc = self.get_document(document_id)
        chunks = self._vector_store.list_document_chunks(document_id, limit=limit, offset=offset)
        return ChunkListResponse(
            document_id=doc.document_id,
            filename=doc.filename,
            total_chunks=doc.chunk_count,
            chunks=chunks,
        )

    def delete_document(self, document_id: str) -> DocumentRecord:
        doc = self.get_document(document_id)
        self._vector_store.delete_document(document_id)
        self._registry.delete_document(document_id)
        self._metrics.record_deletion()
        logger.info("Deleted document and vectors", extra={"document_id": document_id, "filename": doc.filename})
        return doc
