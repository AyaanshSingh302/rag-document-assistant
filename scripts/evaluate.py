"""CLI runner for the RAG evaluation benchmark (evals/dataset.json)."""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.api.deps import ServiceContainer
from app.core.config import Settings
from evals.evaluator import load_eval_dataset, run_evaluation
from scripts.pdf_builder import SAMPLE_DOCUMENTS, build_pdf_bytes


async def _run() -> int:
    dataset_path = PROJECT_ROOT / "evals" / "dataset.json"
    dataset = load_eval_dataset(dataset_path)

    with tempfile.TemporaryDirectory() as tmp:
        settings = Settings(
            app_env="test",
            log_level="WARNING",
            qdrant_mode="memory",
            sqlite_db_path=Path(tmp) / "eval_registry.db",
            llm_provider="local",
            embedding_provider="local",
        )
        container = ServiceContainer.create(settings)
        try:
            for filename, pages in SAMPLE_DOCUMENTS.items():
                container.ingestion_service.ingest_pdf_bytes(
                    build_pdf_bytes(pages),
                    filename=filename,
                    namespace="eval",
                )
            summary = await run_evaluation(container.query_service, dataset)
            print(json.dumps(summary.to_dict(), indent=2))
            return 0 if summary.passed_cases == summary.total_cases else 1
        finally:
            container.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_run()))
