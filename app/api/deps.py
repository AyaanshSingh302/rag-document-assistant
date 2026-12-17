"""Application service container and FastAPI dependency providers."""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import Request
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from app.core.config import Settings
from app.core.metrics import MetricsRegistry
from app.db.registry import DocumentRegistry
from app.db.vector_store import QdrantVectorRepository
from app.rag.chunker import PDFChunker, TokenCounter
from app.rag.citation import CitationVerifier
from app.rag.embeddings import SparseBM25Vectorizer, build_dense_embeddings
from app.rag.llm import build_chat_model
from app.rag.retriever import HybridQdrantRetriever
from app.services.ingestion import IngestionService
from app.services.query import QueryService


@dataclass(slots=True)
class ServiceContainer:
    """Holds long-lived application dependencies initialized at startup."""

    settings: Settings
    metrics: MetricsRegistry
    registry: DocumentRegistry
    vector_store: QdrantVectorRepository
    dense_embeddings: Embeddings
    sparse_vectorizer: SparseBM25Vectorizer
    chat_model: BaseChatModel
    chunker: PDFChunker
    retriever: HybridQdrantRetriever
    citation_verifier: CitationVerifier
    ingestion_service: IngestionService
    query_service: QueryService

    @classmethod
    def create(cls, settings: Settings) -> ServiceContainer:
        if settings.qdrant_mode != "memory":
            settings.ensure_directories()

        metrics = MetricsRegistry()
        token_counter = TokenCounter()
        dense_embeddings, vector_dim = build_dense_embeddings(settings)
        sparse_vectorizer = SparseBM25Vectorizer()
        chat_model = build_chat_model(settings)

        registry = DocumentRegistry(settings.sqlite_db_path)
        vector_store = QdrantVectorRepository(settings, vector_size=vector_dim)
        chunker = PDFChunker(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            min_chunk_chars=settings.min_chunk_chars,
            token_counter=token_counter,
        )
        retriever = HybridQdrantRetriever(
            settings=settings,
            vector_store=vector_store,
            dense_embeddings=dense_embeddings,
            sparse_vectorizer=sparse_vectorizer,
            token_counter=token_counter,
        )
        citation_verifier = CitationVerifier(settings)
        ingestion_service = IngestionService(
            settings=settings,
            registry=registry,
            vector_store=vector_store,
            dense_embeddings=dense_embeddings,
            sparse_vectorizer=sparse_vectorizer,
            chunker=chunker,
            metrics=metrics,
        )
        query_service = QueryService(
            settings=settings,
            retriever=retriever,
            chat_model=chat_model,
            citation_verifier=citation_verifier,
            metrics=metrics,
        )
        return cls(
            settings=settings,
            metrics=metrics,
            registry=registry,
            vector_store=vector_store,
            dense_embeddings=dense_embeddings,
            sparse_vectorizer=sparse_vectorizer,
            chat_model=chat_model,
            chunker=chunker,
            retriever=retriever,
            citation_verifier=citation_verifier,
            ingestion_service=ingestion_service,
            query_service=query_service,
        )

    def close(self) -> None:
        self.vector_store.close()
        self.registry.close()


def get_container(request: Request) -> ServiceContainer:
    return request.app.state.container  # type: ignore[no-any-return]


def get_ingestion_service(request: Request) -> IngestionService:
    return get_container(request).ingestion_service


def get_query_service(request: Request) -> QueryService:
    return get_container(request).query_service


def get_metrics(request: Request) -> MetricsRegistry:
    return get_container(request).metrics


def get_app_settings(request: Request) -> Settings:
    return get_container(request).settings
