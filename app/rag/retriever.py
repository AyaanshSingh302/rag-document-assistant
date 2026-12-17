"""LangChain BaseRetriever combining Qdrant dense+sparse RRF hybrid search and MMR reranking."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict, PrivateAttr

from app.core.config import Settings
from app.core.exceptions import UpstreamLLMError
from app.db.vector_store import QdrantVectorRepository, VectorSearchHit
from app.models.schemas import MetadataFilter
from app.rag.chunker import TokenCounter
from app.rag.embeddings import SparseBM25Vectorizer


@dataclass(slots=True)
class RankedChunk:
    """Retrieved and reranked document chunk with granular score attribution."""

    rank: int
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    chunk_index: int
    char_start: int
    char_end: int
    section_title: str | None
    text: str
    token_count: int
    score: float
    dense_score: float
    sparse_score: float
    rrf_score: float
    dense_vector: list[float] | None = None

    def to_langchain_document(self) -> Document:
        return Document(
            page_content=self.text,
            metadata={
                "chunk_id": self.chunk_id,
                "document_id": self.document_id,
                "filename": self.filename,
                "page_number": self.page_number,
                "chunk_index": self.chunk_index,
                "char_start": self.char_start,
                "char_end": self.char_end,
                "section_title": self.section_title,
                "token_count": self.token_count,
                "score": self.score,
                "dense_score": self.dense_score,
                "sparse_score": self.sparse_score,
                "rrf_score": self.rrf_score,
            },
        )


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


def _sparse_dot(
    query_sparse: dict[int, float],
    doc_indices: list[int],
    doc_values: list[float],
) -> float:
    if not query_sparse or not doc_indices:
        return 0.0
    total = 0.0
    for idx, val in zip(doc_indices, doc_values, strict=True):
        q_val = query_sparse.get(idx)
        if q_val is not None:
            total += q_val * val
    return max(0.0, min(1.0, total))


class HybridQdrantRetriever(BaseRetriever):
    """LangChain retriever executing Qdrant hybrid (dense + sparse RRF) search and MMR reranking."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    _settings: Settings = PrivateAttr()
    _vector_store: QdrantVectorRepository = PrivateAttr()
    _dense_embeddings: Embeddings = PrivateAttr()
    _sparse_vectorizer: SparseBM25Vectorizer = PrivateAttr()
    _token_counter: TokenCounter = PrivateAttr()

    def __init__(
        self,
        *,
        settings: Settings,
        vector_store: QdrantVectorRepository,
        dense_embeddings: Embeddings,
        sparse_vectorizer: SparseBM25Vectorizer,
        token_counter: TokenCounter | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._settings = settings
        self._vector_store = vector_store
        self._dense_embeddings = dense_embeddings
        self._sparse_vectorizer = sparse_vectorizer
        self._token_counter = token_counter or TokenCounter()

    def retrieve_with_details(
        self,
        query: str,
        *,
        top_k: int | None = None,
        rerank_top_k: int | None = None,
        hybrid_search: bool | None = None,
        filters: MetadataFilter | None = None,
    ) -> tuple[list[RankedChunk], float, float]:
        """Retrieve candidates via Qdrant, fuse ranks with RRF, and rerank via MMR."""
        effective_top_k = top_k or self._settings.retrieval_top_k
        effective_rerank_k = min(rerank_top_k or self._settings.rerank_top_k, effective_top_k)
        use_hybrid = (
            self._settings.hybrid_search_enabled
            if hybrid_search is None
            else hybrid_search
        )

        t_ret_start = time.perf_counter()
        try:
            query_dense = self._dense_embeddings.embed_query(query)
        except Exception as exc:
            raise UpstreamLLMError(f"Query embedding failed: {exc}") from exc

        dense_hits = self._vector_store.search_dense(
            query_dense,
            limit=effective_top_k,
            filters=filters,
            with_vectors=True,
        )

        sparse_indices, sparse_values = self._sparse_vectorizer.encode(query)
        sparse_hits: list[VectorSearchHit] = []
        if use_hybrid and sparse_indices:
            sparse_hits = self._vector_store.search_sparse(
                sparse_indices,
                sparse_values,
                limit=effective_top_k,
                filters=filters,
                with_vectors=True,
            )

        retrieval_ms = round((time.perf_counter() - t_ret_start) * 1000, 2)
        t_rerank_start = time.perf_counter()

        candidates = self._fuse_candidates(
            query_dense=query_dense,
            query_sparse_indices=sparse_indices,
            query_sparse_values=sparse_values,
            dense_hits=dense_hits,
            sparse_hits=sparse_hits,
            use_hybrid=use_hybrid,
        )
        reranked = self._mmr_rerank(
            candidates,
            top_k=effective_rerank_k,
            max_tokens=self._settings.max_context_tokens,
        )
        rerank_ms = round((time.perf_counter() - t_rerank_start) * 1000, 2)
        return reranked, retrieval_ms, rerank_ms

    def _fuse_candidates(
        self,
        *,
        query_dense: list[float],
        query_sparse_indices: list[int],
        query_sparse_values: list[float],
        dense_hits: list[VectorSearchHit],
        sparse_hits: list[VectorSearchHit],
        use_hybrid: bool,
    ) -> list[RankedChunk]:
        rrf_k = self._settings.rrf_k
        alpha = self._settings.hybrid_alpha
        query_sparse_map = dict(zip(query_sparse_indices, query_sparse_values, strict=True))

        merged: dict[str, dict[str, Any]] = {}

        for rank, hit in enumerate(dense_hits, start=1):
            entry = merged.setdefault(
                hit.point_id,
                {
                    "hit": hit,
                    "dense_rank": None,
                    "sparse_rank": None,
                    "dense_score": None,
                    "sparse_score": None,
                },
            )
            entry["dense_rank"] = rank
            entry["dense_score"] = max(0.0, min(1.0, float(hit.score)))
            if hit.dense_vector is not None:
                entry["hit"] = hit

        for rank, hit in enumerate(sparse_hits, start=1):
            entry = merged.setdefault(
                hit.point_id,
                {
                    "hit": hit,
                    "dense_rank": None,
                    "sparse_rank": None,
                    "dense_score": None,
                    "sparse_score": None,
                },
            )
            entry["sparse_rank"] = rank
            entry["sparse_score"] = max(0.0, min(1.0, float(hit.score)))
            if entry["hit"].dense_vector is None and hit.dense_vector is not None:
                entry["hit"] = hit

        candidates: list[RankedChunk] = []
        for entry in merged.values():
            hit: VectorSearchHit = entry["hit"]
            payload = hit.payload
            text = str(payload.get("text", ""))

            dense_score = entry["dense_score"]
            if dense_score is None:
                if hit.dense_vector is not None:
                    dense_score = max(0.0, _cosine_similarity(query_dense, hit.dense_vector))
                else:
                    dense_score = 0.0

            sparse_score = entry["sparse_score"]
            if sparse_score is None and use_hybrid and query_sparse_map:
                doc_idx, doc_vals = self._sparse_vectorizer.encode(text)
                sparse_score = _sparse_dot(query_sparse_map, doc_idx, doc_vals)
            elif sparse_score is None:
                sparse_score = 0.0

            rrf_score = 0.0
            if entry["dense_rank"] is not None:
                rrf_score += 1.0 / (rrf_k + entry["dense_rank"])
            if entry["sparse_rank"] is not None:
                rrf_score += 1.0 / (rrf_k + entry["sparse_rank"])

            if use_hybrid:
                calibrated = alpha * dense_score + (1.0 - alpha) * sparse_score
            else:
                calibrated = dense_score

            token_count = int(payload.get("token_count") or self._token_counter.count(text))
            candidates.append(
                RankedChunk(
                    rank=0,
                    chunk_id=str(payload.get("chunk_id") or hit.point_id),
                    document_id=str(payload.get("document_id", "")),
                    filename=str(payload.get("filename", "unknown.pdf")),
                    page_number=int(payload.get("page_number", 1)),
                    chunk_index=int(payload.get("chunk_index", 0)),
                    char_start=int(payload.get("char_start", 0)),
                    char_end=int(payload.get("char_end", len(text))),
                    section_title=payload.get("section_title"),
                    text=text,
                    token_count=token_count,
                    score=round(calibrated, 4),
                    dense_score=round(dense_score, 4),
                    sparse_score=round(sparse_score, 4),
                    rrf_score=round(rrf_score, 6),
                    dense_vector=hit.dense_vector,
                )
            )

        candidates.sort(
            key=lambda c: (c.score, c.rrf_score),
            reverse=True,
        )
        return candidates

    def _mmr_rerank(
        self,
        candidates: list[RankedChunk],
        *,
        top_k: int,
        max_tokens: int,
    ) -> list[RankedChunk]:
        """Select diverse high-relevance chunks using Maximal Marginal Relevance within token budget."""
        if not candidates:
            return []

        lam = self._settings.mmr_lambda
        remaining = list(candidates)
        selected: list[RankedChunk] = []
        used_tokens = 0

        while remaining and len(selected) < top_k:
            best_idx = 0
            best_mmr = float("-inf")

            for i, cand in enumerate(remaining):
                if not selected:
                    mmr = cand.score + (0.05 * cand.rrf_score)
                else:
                    max_sim = 0.0
                    if cand.dense_vector is not None:
                        for chosen in selected:
                            if chosen.dense_vector is not None:
                                max_sim = max(
                                    max_sim,
                                    max(0.0, _cosine_similarity(cand.dense_vector, chosen.dense_vector)),
                                )
                    mmr = lam * cand.score - (1.0 - lam) * max_sim

                if mmr > best_mmr:
                    best_mmr = mmr
                    best_idx = i

            chosen = remaining.pop(best_idx)
            # Enforce token budget while ensuring at least the top-1 chunk is kept
            if selected and (used_tokens + chosen.token_count > max_tokens):
                continue
            chosen.rank = len(selected) + 1
            selected.append(chosen)
            used_tokens += chosen.token_count

        return selected

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        chunks, _, _ = self.retrieve_with_details(query)
        return [chunk.to_langchain_document() for chunk in chunks]
