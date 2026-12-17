"""Application configuration loaded from environment variables and `.env`."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _parse_str_list(value: object) -> list[str]:
    """Parse comma-separated strings or JSON arrays into a stripped string list."""
    if value is None or value == "":
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return []
        if raw.startswith("["):
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
        return [part.strip() for part in raw.split(",") if part.strip()]
    raise ValueError(f"Cannot parse list from {type(value).__name__}")


class Settings(BaseSettings):
    """Typed runtime configuration for the RAG Document Assistant API."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "rag-document-assistant"
    app_env: Literal["development", "staging", "production", "test"] = "development"
    app_version: str = "1.0.0"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_format: Literal["json", "console"] = "json"
    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])
    api_keys: list[str] = Field(default_factory=list)

    # Storage & Registry
    data_dir: Path = Path("./data")
    sqlite_db_path: Path = Path("./data/registry.db")

    # Vector Database (Qdrant)
    qdrant_mode: Literal["local", "memory", "remote"] = "local"
    qdrant_path: Path = Path("./data/qdrant")
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_collection_name: str = "rag_documents"
    qdrant_distance: Literal["cosine", "dot", "euclid"] = "cosine"

    # LLM & Embedding Providers
    llm_provider: Literal["local", "openai"] = "local"
    embedding_provider: Literal["local", "openai"] = "local"
    openai_api_key: str | None = None
    openai_base_url: str | None = None
    openai_chat_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = Field(default=384, ge=64, le=4096)
    llm_temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    llm_max_tokens: int = Field(default=1024, ge=64, le=8192)
    llm_timeout_seconds: float = Field(default=45.0, ge=1.0, le=300.0)

    # PDF Ingestion & Chunking
    max_file_size_mb: int = Field(default=25, ge=1, le=200)
    chunk_size: int = Field(default=900, ge=100, le=8000)
    chunk_overlap: int = Field(default=180, ge=0, le=2000)
    min_chunk_chars: int = Field(default=40, ge=1, le=500)
    default_dedup_policy: Literal["skip", "overwrite", "error"] = "skip"

    # Retrieval, Hybrid Search & Reranking
    retrieval_top_k: int = Field(default=8, ge=1, le=50)
    rerank_top_k: int = Field(default=5, ge=1, le=25)
    hybrid_search_enabled: bool = True
    hybrid_alpha: float = Field(default=0.65, ge=0.0, le=1.0)
    rrf_k: int = Field(default=60, ge=1, le=200)
    mmr_lambda: float = Field(default=0.75, ge=0.0, le=1.0)
    max_context_tokens: int = Field(default=3500, ge=256, le=32000)

    # Strict Citations & Grounding Guardrails
    min_relevance_score: float = Field(default=0.18, ge=0.0, le=1.0)
    strict_citation_mode: bool = True
    require_inline_citations: bool = True
    min_faithfulness_score: float = Field(default=0.15, ge=0.0, le=1.0)
    abstention_message: str = (
        "I could not find sufficient verified information in the ingested documents "
        "to answer this question with strict source citations."
    )

    @field_validator("cors_origins", "api_keys", mode="before")
    @classmethod
    def _validate_str_list(cls, value: object) -> list[str]:
        return _parse_str_list(value)

    @field_validator("openai_api_key", "openai_base_url", "qdrant_api_key", mode="before")
    @classmethod
    def _empty_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @model_validator(mode="after")
    def _validate_cross_fields(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be strictly smaller than chunk_size")
        if self.rerank_top_k > self.retrieval_top_k:
            self.rerank_top_k = self.retrieval_top_k
        return self

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024

    def ensure_directories(self) -> None:
        """Create local storage directories when using disk-backed modes."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.sqlite_db_path.parent.mkdir(parents=True, exist_ok=True)
        if self.qdrant_mode == "local":
            self.qdrant_path.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
