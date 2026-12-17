"""RAG query, SSE streaming, and retrieval diagnostic routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

from app.api.deps import get_query_service
from app.core.logging import request_id_ctx
from app.core.security import verify_api_key
from app.models.schemas import QueryRequest, QueryResponse, RetrieveRequest, RetrieveResponse
from app.services.query import QueryService

router = APIRouter(
    prefix="/api/v1",
    tags=["RAG Query"],
    dependencies=[Depends(verify_api_key)],
)


@router.post("/retrieve", response_model=RetrieveResponse, summary="Retrieve ranked chunks")
async def retrieve_chunks(
    request: Request,
    payload: RetrieveRequest,
    service: QueryService = Depends(get_query_service),
) -> RetrieveResponse:
    """Run hybrid dense+sparse retrieval and MMR reranking without LLM synthesis."""
    req_id = getattr(request.state, "request_id", request_id_ctx.get("-"))
    return await run_in_threadpool(service.retrieve_only, payload, request_id=req_id)


@router.post("/query", response_model=QueryResponse, summary="Query documents with strict citations")
async def query_documents(
    request: Request,
    payload: QueryRequest,
    service: QueryService = Depends(get_query_service),
) -> QueryResponse:
    """Answer a question strictly from ingested PDFs with verifiable `[n]` source citations."""
    req_id = getattr(request.state, "request_id", request_id_ctx.get("-"))
    return await service.answer_query(payload, request_id=req_id)


@router.post(
    "/query/stream",
    summary="Stream RAG query tokens and citation verification via SSE",
)
async def stream_query_documents(
    request: Request,
    payload: QueryRequest,
    service: QueryService = Depends(get_query_service),
) -> StreamingResponse:
    """Stream `retrieval`, `token`, and verified `done` Server-Sent Events."""
    req_id = getattr(request.state, "request_id", request_id_ctx.get("-"))
    return StreamingResponse(
        service.stream_query(payload, request_id=req_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
