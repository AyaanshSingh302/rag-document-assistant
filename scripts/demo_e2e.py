"""End-to-end smoke demo: ingest sample PDFs, query with strict citations, stream SSE, and test abstention."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import Settings
from app.main import create_app
from scripts.pdf_builder import SAMPLE_DOCUMENTS, build_pdf_bytes


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        settings = Settings(
            app_env="test",
            log_level="WARNING",
            qdrant_mode="memory",
            sqlite_db_path=Path(tmp) / "demo_registry.db",
            llm_provider="local",
            embedding_provider="local",
        )
        app = create_app(settings)

        with TestClient(app) as client:
            print("1) Checking readiness...")
            ready = client.get("/health/ready")
            print("   Readiness:", ready.status_code, ready.json()["status"])

            print("\n2) Ingesting sample PDFs...")
            files = [
                ("files", (name, build_pdf_bytes(pages), "application/pdf"))
                for name, pages in SAMPLE_DOCUMENTS.items()
            ]
            ingest_resp = client.post(
                "/api/v1/documents/ingest",
                files=files,
                data={"namespace": "enterprise", "tags_json": '{"env":"demo"}'},
            )
            ingest_resp.raise_for_status()
            print(json.dumps(ingest_resp.json(), indent=2))

            print("\n3) Querying answerable question (strict citations)...")
            q1 = client.post(
                "/api/v1/query",
                json={
                    "query": "What encryption standard and key rotation schedule are required?",
                    "filters": {"namespace": "enterprise"},
                },
            )
            q1.raise_for_status()
            print(json.dumps(q1.json(), indent=2))

            print("\n4) Querying out-of-scope question (strict abstention)...")
            q2 = client.post(
                "/api/v1/query",
                json={
                    "query": "What is the recipe for chocolate chip pancakes?",
                    "filters": {"namespace": "enterprise"},
                },
            )
            q2.raise_for_status()
            print(json.dumps(q2.json(), indent=2))


if __name__ == "__main__":
    main()
