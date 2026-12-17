"""Shared pytest fixtures for isolated in-memory Qdrant and temporary SQLite testing."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from scripts.pdf_builder import SAMPLE_DOCUMENTS, build_pdf_bytes


def build_test_settings(tmp_path: Path, **overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "app_env": "test",
        "log_level": "WARNING",
        "log_format": "console",
        "data_dir": tmp_path,
        "sqlite_db_path": tmp_path / "test_registry.db",
        "qdrant_mode": "memory",
        "qdrant_collection_name": "test_rag_documents",
        "llm_provider": "local",
        "embedding_provider": "local",
        "embedding_dimensions": 384,
    }
    defaults.update(overrides)
    return Settings(**defaults)


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    """FastAPI TestClient backed by isolated memory Qdrant and temp SQLite DB."""
    app = create_app(build_test_settings(tmp_path))
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def sample_pdfs() -> dict[str, bytes]:
    """Return valid multi-page PDF bytes keyed by filename."""
    return {
        filename: build_pdf_bytes(pages)
        for filename, pages in SAMPLE_DOCUMENTS.items()
    }
