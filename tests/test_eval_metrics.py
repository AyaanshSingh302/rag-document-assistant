"""Integration test running the automated RAG evaluation suite."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.api.deps import ServiceContainer
from evals.evaluator import load_eval_dataset, run_evaluation
from scripts.pdf_builder import SAMPLE_DOCUMENTS, build_pdf_bytes
from tests.conftest import build_test_settings


@pytest.mark.asyncio
async def test_rag_evaluation_benchmark(tmp_path: Path) -> None:
    dataset_path = Path(__file__).resolve().parent.parent / "evals" / "dataset.json"
    dataset = load_eval_dataset(dataset_path)

    container = ServiceContainer.create(build_test_settings(tmp_path))
    try:
        for filename, pages in SAMPLE_DOCUMENTS.items():
            container.ingestion_service.ingest_pdf_bytes(
                build_pdf_bytes(pages),
                filename=filename,
                namespace="eval",
            )

        summary = await run_evaluation(container.query_service, dataset)
        assert summary.total_cases == len(dataset)
        assert summary.passed_cases == summary.total_cases
        assert summary.answerable_grounded_rate == 1.0
        assert summary.abstention_accuracy == 1.0
        assert summary.avg_context_recall >= 0.95
        assert summary.avg_citation_precision >= 0.95
        assert summary.avg_faithfulness >= 0.8
    finally:
        container.close()
