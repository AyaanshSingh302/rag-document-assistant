"""End-to-end RAG query service with LangChain LCEL execution, SSE streaming, and citation checks."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import AsyncIterator

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser

from app.core.config import Settings
from app.core.exceptions import UpstreamLLMError
from app.core.metrics import MetricsRegistry
from app.models.schemas import (
    LatencyBreakdown,
    QueryRequest,
    QueryResponse,
    RetrieveRequest,
    RetrieveResponse,
    RetrievedChunkResponse,
)
from app.rag.citation import CitationVerifier
from app.rag.prompts import build_rag_prompt, format_context_blocks
from app.rag.retriever import HybridQdrantRetriever, RankedChunk

logger = logging.getLogger(__name__)


def _to_chunk_response(chunk: RankedChunk) -> RetrievedChunkResponse:
    return RetrievedChunkResponse(
        rank=chunk.rank,
        chunk_id=chunk.chunk_id,
        document_id=chunk.document_id,
        filename=chunk.filename,
        page_number=chunk.page_number,
        chunk_index=chunk.chunk_index,
        char_start=chunk.char_start,
        char_end=chunk.char_end,
        section_title=chunk.section_title,
        score=chunk.score,
        dense_score=chunk.dense_score,
        sparse_score=chunk.sparse_score,
        rrf_score=chunk.rrf_score,
        text=chunk.text,
    )


def _format_sse(event: str, data: object) -> str:
    payload = json.dumps(data, default=str)
    return f"event: {event}\ndata: {payload}\n\n"


class QueryService:
    """Executes retrieval, LangChain grounded generation, streaming, and citation verification."""

    def __init__(
        self,
        *,
        settings: Settings,
        retriever: HybridQdrantRetriever,
        chat_model: BaseChatModel,
        citation_verifier: CitationVerifier,
        metrics: MetricsRegistry,
    ) -> None:
        self._settings = settings
        self._retriever = retriever
        self._chat_model = chat_model
        self._verifier = citation_verifier
        self._metrics = metrics
        self._prompt = build_rag_prompt()
        self._chain = self._prompt | self._chat_model | StrOutputParser()

    def retrieve_only(self, request: RetrieveRequest, *, request_id: str) -> RetrieveResponse:
        """Execute hybrid retrieval and MMR reranking without LLM generation."""
        chunks, retrieval_ms, rerank_ms = self._retriever.retrieve_with_details(
            request.query,
            top_k=request.top_k,
            rerank_top_k=request.rerank_top_k,
            hybrid_search=request.hybrid_search,
            filters=request.filters,
        )
        use_hybrid = (
            self._settings.hybrid_search_enabled
            if request.hybrid_search is None
            else request.hybrid_search
        )
        return RetrieveResponse(
            request_id=request_id,
            query=request.query,
            hybrid_search=use_hybrid,
            retrieval_ms=retrieval_ms,
            rerank_ms=rerank_ms,
            chunks=[_to_chunk_response(chunk) for chunk in chunks],
        )

    async def answer_query(self, request: QueryRequest, *, request_id: str) -> QueryResponse:
        """Run full RAG pipeline: retrieve -> relevance gate -> generate -> strictly verify citations."""
        t_total_start = time.perf_counter()
        chunks, retrieval_ms, rerank_ms = self._retriever.retrieve_with_details(
            request.query,
            top_k=request.top_k,
            rerank_top_k=request.rerank_top_k,
            hybrid_search=request.hybrid_search,
            filters=request.filters,
        )

        min_score = (
            self._settings.min_relevance_score
            if request.min_relevance_score is None
            else request.min_relevance_score
        )
        best_score = max((chunk.score for chunk in chunks), default=0.0)

        if not chunks or best_score < min_score:
            reason = (
                "No relevant document chunks matched the query."
                if not chunks
                else f"Top chunk relevance ({best_score:.3f}) is below threshold ({min_score:.3f})."
            )
            verified = self._verifier.build_abstention(warning=reason)
            total_ms = round((time.perf_counter() - t_total_start) * 1000, 2)
            self._metrics.record_query(
                grounded=False,
                abstained=True,
                total_ms=total_ms,
                retrieval_ms=retrieval_ms,
                citation_coverage=0.0,
            )
            return QueryResponse(
                request_id=request_id,
                query=request.query,
                answer=verified.answer,
                citations=[],
                grounded=False,
                abstained=True,
                verification=verified.verification,
                latency=LatencyBreakdown(
                    retrieval_ms=retrieval_ms,
                    rerank_ms=rerank_ms,
                    generation_ms=0.0,
                    verification_ms=0.0,
                    total_ms=total_ms,
                ),
                context_chunks=[_to_chunk_response(c) for c in chunks] if request.include_context else None,
            )

        context_str = format_context_blocks(chunks)
        t_gen_start = time.perf_counter()
        try:
            raw_answer = await self._chain.ainvoke(
                {"context": context_str, "question": request.query}
            )
        except Exception as exc:
            raise UpstreamLLMError(f"LLM generation failed: {exc}") from exc
        generation_ms = round((time.perf_counter() - t_gen_start) * 1000, 2)

        t_ver_start = time.perf_counter()
        verified = self._verifier.verify(
            raw_answer,
            chunks,
            strict_citations=request.strict_citations,
        )
        verification_ms = round((time.perf_counter() - t_ver_start) * 1000, 2)
        total_ms = round((time.perf_counter() - t_total_start) * 1000, 2)

        self._metrics.record_query(
            grounded=verified.verification.grounded,
            abstained=verified.verification.abstained,
            total_ms=total_ms,
            retrieval_ms=retrieval_ms,
            citation_coverage=verified.verification.citation_coverage,
        )
        logger.info(
            "Completed RAG query",
            extra={
                "grounded": verified.verification.grounded,
                "abstained": verified.verification.abstained,
                "citations_count": len(verified.citations),
                "total_ms": total_ms,
            },
        )
        return QueryResponse(
            request_id=request_id,
            query=request.query,
            answer=verified.answer,
            citations=verified.citations,
            grounded=verified.verification.grounded,
            abstained=verified.verification.abstained,
            verification=verified.verification,
            latency=LatencyBreakdown(
                retrieval_ms=retrieval_ms,
                rerank_ms=rerank_ms,
                generation_ms=generation_ms,
                verification_ms=verification_ms,
                total_ms=total_ms,
            ),
            context_chunks=[_to_chunk_response(c) for c in chunks] if request.include_context else None,
        )

    async def stream_query(self, request: QueryRequest, *, request_id: str) -> AsyncIterator[str]:
        """Stream retrieval metadata, answer tokens, and final citation verification as SSE."""
        t_total_start = time.perf_counter()
        chunks, retrieval_ms, rerank_ms = self._retriever.retrieve_with_details(
            request.query,
            top_k=request.top_k,
            rerank_top_k=request.rerank_top_k,
            hybrid_search=request.hybrid_search,
            filters=request.filters,
        )

        yield _format_sse(
            "retrieval",
            {
                "request_id": request_id,
                "retrieval_ms": retrieval_ms,
                "rerank_ms": rerank_ms,
                "chunks": [_to_chunk_response(c).model_dump() for c in chunks],
            },
        )

        min_score = (
            self._settings.min_relevance_score
            if request.min_relevance_score is None
            else request.min_relevance_score
        )
        best_score = max((chunk.score for chunk in chunks), default=0.0)

        if not chunks or best_score < min_score:
            reason = (
                "No relevant document chunks matched the query."
                if not chunks
                else f"Top chunk relevance ({best_score:.3f}) is below threshold ({min_score:.3f})."
            )
            verified = self._verifier.build_abstention(warning=reason)
            total_ms = round((time.perf_counter() - t_total_start) * 1000, 2)
            self._metrics.record_query(
                grounded=False,
                abstained=True,
                total_ms=total_ms,
                retrieval_ms=retrieval_ms,
                citation_coverage=0.0,
            )
            yield _format_sse("token", {"token": verified.answer})
            response = QueryResponse(
                request_id=request_id,
                query=request.query,
                answer=verified.answer,
                citations=[],
                grounded=False,
                abstained=True,
                verification=verified.verification,
                latency=LatencyBreakdown(
                    retrieval_ms=retrieval_ms,
                    rerank_ms=rerank_ms,
                    generation_ms=0.0,
                    verification_ms=0.0,
                    total_ms=total_ms,
                ),
                context_chunks=[_to_chunk_response(c) for c in chunks] if request.include_context else None,
            )
            yield _format_sse("done", response.model_dump(mode="json"))
            return

        context_str = format_context_blocks(chunks)
        t_gen_start = time.perf_counter()
        raw_parts: list[str] = []
        try:
            async for delta in self._chain.astream(
                {"context": context_str, "question": request.query}
            ):
                if delta:
                    raw_parts.append(delta)
                    yield _format_sse("token", {"token": delta})
        except Exception as exc:
            yield _format_sse(
                "error",
                {"request_id": request_id, "error_code": "upstream_llm_error", "message": str(exc)},
            )
            return

        generation_ms = round((time.perf_counter() - t_gen_start) * 1000, 2)
        raw_answer = "".join(raw_parts)

        t_ver_start = time.perf_counter()
        verified = self._verifier.verify(
            raw_answer,
            chunks,
            strict_citations=request.strict_citations,
        )
        verification_ms = round((time.perf_counter() - t_ver_start) * 1000, 2)
        total_ms = round((time.perf_counter() - t_total_start) * 1000, 2)

        self._metrics.record_query(
            grounded=verified.verification.grounded,
            abstained=verified.verification.abstained,
            total_ms=total_ms,
            retrieval_ms=retrieval_ms,
            citation_coverage=verified.verification.citation_coverage,
        )

        response = QueryResponse(
            request_id=request_id,
            query=request.query,
            answer=verified.answer,
            citations=verified.citations,
            grounded=verified.verification.grounded,
            abstained=verified.verification.abstained,
            verification=verified.verification,
            latency=LatencyBreakdown(
                retrieval_ms=retrieval_ms,
                rerank_ms=rerank_ms,
                generation_ms=generation_ms,
                verification_ms=verification_ms,
                total_ms=total_ms,
            ),
            context_chunks=[_to_chunk_response(c) for c in chunks] if request.include_context else None,
        )
        yield _format_sse("done", response.model_dump(mode="json"))
