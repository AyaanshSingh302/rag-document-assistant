"""API request/response models and internal domain structures."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

DedupPolicy = Literal["skip", "overwrite", "error"]
DocumentStatus = Literal["indexed", "failed"]


class MetadataFilter(BaseModel):
    """Metadata constraints applied during vector and sparse retrieval."""

    document_ids: list[str] | None = Field(
        default=None,
        description="Restrict search to specific document UUIDs.",
    )
    filenames: list[str] | None = Field(
        default=None,
        description="Restrict search to specific PDF filenames.",
    )
    namespace: str | None = Field(
        default=None,
        description="Optional tenant or knowledge-base namespace.",
    )
    tags: dict[str, str] | None = Field(
        default=None,
        description="Key-value tag pairs that must all match chunk metadata.",
    )
    page_numbers: list[int] | None = Field(
        default=None,
        description="Restrict search to specific 1-indexed PDF page numbers.",
    )


class DocumentRecord(BaseModel):
    """Persistent document registry record."""

    document_id: str
    filename: str
    sha256: str
    file_size_bytes: int
    page_count: int
    extracted_pages: int
    chunk_count: int
    namespace: str = "default"
    tags: dict[str, str] = Field(default_factory=dict)
    status: DocumentStatus = "indexed"
    warnings: list[str] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime


class DocumentListResponse(BaseModel):
    """Paginated list of ingested documents."""

    total: int
    limit: int
    offset: int
    documents: list[DocumentRecord]


class ChunkPreview(BaseModel):
    """Chunk record with provenance metadata."""

    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    chunk_index: int
    char_start: int
    char_end: int
    section_title: str | None = None
    token_count: int
    text: str
    namespace: str = "default"
    tags: dict[str, str] = Field(default_factory=dict)


class ChunkListResponse(BaseModel):
    """Paginated chunk listing for a document."""

    document_id: str
    filename: str
    total_chunks: int
    chunks: list[ChunkPreview]


class IngestResultItem(BaseModel):
    """Outcome for a single ingested PDF file."""

    document_id: str
    filename: str
    sha256: str
    status: Literal["indexed", "skipped_duplicate", "overwritten"]
    page_count: int
    extracted_pages: int
    chunk_count: int
    namespace: str = "default"
    tags: dict[str, str] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    duration_ms: float


class IngestResponse(BaseModel):
    """Response for single or batch PDF ingestion."""

    request_id: str
    total_files: int
    indexed_files: int
    skipped_files: int
    results: list[IngestResultItem]


class DeleteDocumentResponse(BaseModel):
    """Confirmation payload after deleting a document and its vectors."""

    request_id: str
    document_id: str
    filename: str
    deleted_vectors: bool


class RetrieveRequest(BaseModel):
    """Debug/direct retrieval request (no LLM synthesis)."""

    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=50)
    rerank_top_k: int | None = Field(default=None, ge=1, le=25)
    hybrid_search: bool | None = None
    filters: MetadataFilter | None = None


class RetrievedChunkResponse(BaseModel):
    """Single retrieved chunk with hybrid & reranking score breakdown."""

    rank: int
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    chunk_index: int
    char_start: int
    char_end: int
    section_title: str | None = None
    score: float = Field(..., description="Final calibrated relevance score in [0, 1].")
    dense_score: float = 0.0
    sparse_score: float = 0.0
    rrf_score: float = 0.0
    text: str


class RetrieveResponse(BaseModel):
    """Response from the retrieval diagnostic endpoint."""

    request_id: str
    query: str
    hybrid_search: bool
    retrieval_ms: float
    rerank_ms: float
    chunks: list[RetrievedChunkResponse]


class QueryRequest(BaseModel):
    """RAG question-answering request with strict citation controls."""

    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=50,
        description="Initial candidate pool size before MMR reranking.",
    )
    rerank_top_k: int | None = Field(
        default=None,
        ge=1,
        le=25,
        description="Maximum chunks supplied as LLM context.",
    )
    hybrid_search: bool | None = Field(
        default=None,
        description="Override default hybrid dense+sparse RRF search setting.",
    )
    strict_citations: bool | None = Field(
        default=None,
        description="Enforce strict citation verification and abstention guardrails.",
    )
    min_relevance_score: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Minimum calibrated relevance score required before answering.",
    )
    include_context: bool = Field(
        default=False,
        description="Include full retrieved chunks alongside citations for inspection.",
    )
    filters: MetadataFilter | None = None


class Citation(BaseModel):
    """Verified source citation linked to an inline `[n]` marker."""

    citation_id: int = Field(..., ge=1)
    document_id: str
    filename: str
    page_number: int = Field(..., ge=1)
    chunk_index: int = Field(..., ge=0)
    section_title: str | None = None
    score: float
    quote_excerpt: str
    char_start: int = Field(..., ge=0)
    char_end: int = Field(..., ge=0)


class VerificationReport(BaseModel):
    """Post-generation strict citation verification report."""

    grounded: bool
    abstained: bool
    citation_coverage: float = Field(..., ge=0.0, le=1.0)
    faithfulness_score: float = Field(..., ge=0.0, le=1.0)
    valid_citation_ids: list[int] = Field(default_factory=list)
    removed_invalid_citations: list[int] = Field(default_factory=list)
    uncited_sentence_count: int = Field(default=0, ge=0)
    warnings: list[str] = Field(default_factory=list)


class LatencyBreakdown(BaseModel):
    """Per-stage execution timings in milliseconds."""

    retrieval_ms: float
    rerank_ms: float
    generation_ms: float
    verification_ms: float
    total_ms: float


class QueryResponse(BaseModel):
    """Complete RAG query response with strict source citations."""

    request_id: str
    query: str
    answer: str
    citations: list[Citation]
    grounded: bool
    abstained: bool
    verification: VerificationReport
    latency: LatencyBreakdown
    context_chunks: list[RetrievedChunkResponse] | None = None


class HealthResponse(BaseModel):
    """Liveness probe response."""

    status: Literal["ok"] = "ok"
    app_name: str
    version: str
    environment: str


class ReadinessResponse(BaseModel):
    """Readiness probe reporting vector DB, registry, and provider status."""

    status: Literal["ready", "degraded"]
    qdrant_ok: bool
    registry_ok: bool
    qdrant_mode: str
    collection_name: str
    indexed_documents: int
    indexed_vectors: int
    llm_provider: str
    embedding_provider: str
    details: dict[str, Any] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    """Standardized error envelope."""

    request_id: str
    error_code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)
