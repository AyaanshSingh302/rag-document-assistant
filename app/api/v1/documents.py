"""PDF document ingestion, listing, chunk inspection, and deletion routes."""

from __future__ import annotations

import json
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Query, Request, UploadFile, status
from fastapi.concurrency import run_in_threadpool

from app.api.deps import get_ingestion_service
from app.core.exceptions import DocumentValidationError
from app.core.logging import request_id_ctx
from app.core.security import verify_api_key
from app.models.schemas import (
    ChunkListResponse,
    DedupPolicy,
    DeleteDocumentResponse,
    DocumentListResponse,
    DocumentRecord,
    IngestResponse,
    IngestResultItem,
)
from app.services.ingestion import IngestionService

router = APIRouter(
    prefix="/api/v1/documents",
    tags=["Documents"],
    dependencies=[Depends(verify_api_key)],
)


def _parse_tags_json(tags_json: str | None) -> dict[str, str]:
    if not tags_json or not tags_json.strip():
        return {}
    try:
        parsed = json.loads(tags_json)
    except json.JSONDecodeError as exc:
        raise DocumentValidationError(f"Invalid tags_json payload: {exc}") from exc
    if not isinstance(parsed, dict):
        raise DocumentValidationError("tags_json must decode to a JSON object of string key/value pairs.")
    return {str(k): str(v) for k, v in parsed.items()}


@router.post(
    "/ingest",
    response_model=IngestResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Ingest one or more PDF documents",
)
async def ingest_documents(
    request: Request,
    files: Annotated[list[UploadFile], File(description="One or more PDF files to ingest.")],
    namespace: Annotated[str, Form(description="Tenant or knowledge-base namespace.")] = "default",
    tags_json: Annotated[
        str | None,
        Form(description='Optional JSON object of metadata tags, e.g. {"dept":"security"}.'),
    ] = None,
    dedup_policy: Annotated[
        DedupPolicy | None,
        Form(description="Duplicate SHA-256 handling policy: skip, overwrite, or error."),
    ] = None,
    service: IngestionService = Depends(get_ingestion_service),
) -> IngestResponse:
    """Validate, extract text, chunk, embed, and index uploaded PDFs into Qdrant."""
    if not files:
        raise DocumentValidationError("At least one PDF file must be uploaded.")

    tags = _parse_tags_json(tags_json)
    results: list[IngestResultItem] = []

    for upload in files:
        content = await upload.read()
        item = await run_in_threadpool(
            service.ingest_pdf_bytes,
            content,
            filename=upload.filename or "document.pdf",
            namespace=namespace,
            tags=tags,
            dedup_policy=dedup_policy,
        )
        results.append(item)

    indexed_files = sum(1 for r in results if r.status in ("indexed", "overwritten"))
    skipped_files = sum(1 for r in results if r.status == "skipped_duplicate")
    req_id = getattr(request.state, "request_id", request_id_ctx.get("-"))

    return IngestResponse(
        request_id=req_id,
        total_files=len(results),
        indexed_files=indexed_files,
        skipped_files=skipped_files,
        results=results,
    )


@router.get("", response_model=DocumentListResponse, summary="List ingested documents")
def list_documents(
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    namespace: str | None = None,
    filename: str | None = None,
    service: IngestionService = Depends(get_ingestion_service),
) -> DocumentListResponse:
    """Return a paginated list of ingested PDFs with chunk and page counts."""
    return service.list_documents(
        limit=limit,
        offset=offset,
        namespace=namespace,
        filename=filename,
    )


@router.get("/{document_id}", response_model=DocumentRecord, summary="Get document metadata")
def get_document(
    document_id: str,
    service: IngestionService = Depends(get_ingestion_service),
) -> DocumentRecord:
    """Fetch metadata for a specific ingested document."""
    return service.get_document(document_id)


@router.get(
    "/{document_id}/chunks",
    response_model=ChunkListResponse,
    summary="Inspect indexed document chunks",
)
def get_document_chunks(
    document_id: str,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
    service: IngestionService = Depends(get_ingestion_service),
) -> ChunkListResponse:
    """Inspect stored text chunks and provenance metadata for a document."""
    return service.list_document_chunks(document_id, limit=limit, offset=offset)


@router.delete(
    "/{document_id}",
    response_model=DeleteDocumentResponse,
    summary="Delete document and its vectors",
)
def delete_document(
    request: Request,
    document_id: str,
    service: IngestionService = Depends(get_ingestion_service),
) -> DeleteDocumentResponse:
    """Delete a document from both the SQLite registry and Qdrant vector collection."""
    deleted = service.delete_document(document_id)
    req_id = getattr(request.state, "request_id", request_id_ctx.get("-"))
    return DeleteDocumentResponse(
        request_id=req_id,
        document_id=deleted.document_id,
        filename=deleted.filename,
        deleted_vectors=True,
    )
