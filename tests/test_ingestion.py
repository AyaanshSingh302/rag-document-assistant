"""Tests for PDF validation, ingestion, deduplication, chunk inspection, and deletion."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app
from scripts.pdf_builder import build_pdf_bytes
from tests.conftest import build_test_settings


def test_ingest_list_inspect_and_delete_lifecycle(
    client: TestClient,
    sample_pdfs: dict[str, bytes],
) -> None:
    files = [
        ("files", (name, content, "application/pdf"))
        for name, content in sample_pdfs.items()
    ]
    resp = client.post(
        "/api/v1/documents/ingest",
        files=files,
        data={"namespace": "secops", "tags_json": '{"team":"security","tier":"prod"}'},
    )
    assert resp.status_code == 201
    payload = resp.json()
    assert payload["total_files"] == 2
    assert payload["indexed_files"] == 2
    assert payload["skipped_files"] == 0

    first_doc_id = payload["results"][0]["document_id"]

    # List documents filtered by namespace
    listed = client.get("/api/v1/documents", params={"namespace": "secops"})
    assert listed.status_code == 200
    assert listed.json()["total"] == 2

    # Fetch single document metadata
    doc_meta = client.get(f"/api/v1/documents/{first_doc_id}")
    assert doc_meta.status_code == 200
    assert doc_meta.json()["tags"] == {"team": "security", "tier": "prod"}

    # Inspect chunks and provenance offsets
    chunks_resp = client.get(f"/api/v1/documents/{first_doc_id}/chunks")
    assert chunks_resp.status_code == 200
    chunks = chunks_resp.json()["chunks"]
    assert len(chunks) >= 1
    assert chunks[0]["page_number"] == 1
    assert chunks[0]["char_end"] > chunks[0]["char_start"]
    assert chunks[0]["section_title"] is not None

    # Delete first document and verify vector + metadata removal
    del_resp = client.delete(f"/api/v1/documents/{first_doc_id}")
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted_vectors"] is True

    assert client.get(f"/api/v1/documents/{first_doc_id}").status_code == 404
    after_list = client.get("/api/v1/documents", params={"namespace": "secops"})
    assert after_list.json()["total"] == 1


def test_deduplication_policies_and_namespace_isolation(
    client: TestClient,
    sample_pdfs: dict[str, bytes],
) -> None:
    pdf_bytes = sample_pdfs["acme_security_policy.pdf"]

    # Initial upload in 'ns-a'
    r1 = client.post(
        "/api/v1/documents/ingest",
        files=[("files", ("policy.pdf", pdf_bytes, "application/pdf"))],
        data={"namespace": "ns-a"},
    )
    assert r1.status_code == 201
    doc_id_a = r1.json()["results"][0]["document_id"]

    # Same content in same namespace with skip policy
    r_skip = client.post(
        "/api/v1/documents/ingest",
        files=[("files", ("policy_copy.pdf", pdf_bytes, "application/pdf"))],
        data={"namespace": "ns-a", "dedup_policy": "skip"},
    )
    assert r_skip.status_code == 201
    assert r_skip.json()["skipped_files"] == 1
    assert r_skip.json()["results"][0]["status"] == "skipped_duplicate"
    assert r_skip.json()["results"][0]["document_id"] == doc_id_a

    # Same content in same namespace with error policy -> 409 Conflict
    r_err = client.post(
        "/api/v1/documents/ingest",
        files=[("files", ("policy.pdf", pdf_bytes, "application/pdf"))],
        data={"namespace": "ns-a", "dedup_policy": "error"},
    )
    assert r_err.status_code == 409
    assert r_err.json()["error_code"] == "duplicate_document"

    # Same content in same namespace with overwrite policy -> reuses document_id and updates tags
    r_over = client.post(
        "/api/v1/documents/ingest",
        files=[("files", ("policy_v2.pdf", pdf_bytes, "application/pdf"))],
        data={"namespace": "ns-a", "dedup_policy": "overwrite", "tags_json": '{"rev":"2"}'},
    )
    assert r_over.status_code == 201
    assert r_over.json()["results"][0]["status"] == "overwritten"
    assert r_over.json()["results"][0]["document_id"] == doc_id_a

    # Same content in different namespace -> separate tenant document
    r_ns_b = client.post(
        "/api/v1/documents/ingest",
        files=[("files", ("policy.pdf", pdf_bytes, "application/pdf"))],
        data={"namespace": "ns-b"},
    )
    assert r_ns_b.status_code == 201
    assert r_ns_b.json()["results"][0]["status"] == "indexed"
    assert r_ns_b.json()["results"][0]["document_id"] != doc_id_a


def test_pdf_validation_rejects_invalid_and_oversized_uploads(tmp_path: Path) -> None:
    app = create_app(build_test_settings(tmp_path, max_file_size_mb=1))
    with TestClient(app) as client:
        # Non-PDF payload
        bad_magic = client.post(
            "/api/v1/documents/ingest",
            files=[("files", ("notes.pdf", b"not actually a pdf", "application/pdf"))],
        )
        assert bad_magic.status_code == 422
        assert bad_magic.json()["error_code"] == "document_validation_error"

        # Empty file
        empty = client.post(
            "/api/v1/documents/ingest",
            files=[("files", ("empty.pdf", b"", "application/pdf"))],
        )
        assert empty.status_code == 422

        # Image/blank PDF with no extractable text
        blank_pdf = build_pdf_bytes(["   "])
        no_text = client.post(
            "/api/v1/documents/ingest",
            files=[("files", ("scan.pdf", blank_pdf, "application/pdf"))],
        )
        assert no_text.status_code == 422

        # Malformed tags JSON
        valid_pdf = build_pdf_bytes(["Hello RAG platform documentation."])
        bad_tags = client.post(
            "/api/v1/documents/ingest",
            files=[("files", ("ok.pdf", valid_pdf, "application/pdf"))],
            data={"tags_json": "{not-valid-json"},
        )
        assert bad_tags.status_code == 422

        # Oversized file (> 1 MB)
        oversized = b"%PDF-1.4\n" + (b"0" * (1024 * 1024 + 64))
        too_big = client.post(
            "/api/v1/documents/ingest",
            files=[("files", ("huge.pdf", oversized, "application/pdf"))],
        )
        assert too_big.status_code == 413
        assert too_big.json()["error_code"] == "file_too_large"


def test_local_disk_persistence_across_app_restarts(
    tmp_path: Path,
    sample_pdfs: dict[str, bytes],
) -> None:
    settings = build_test_settings(
        tmp_path,
        qdrant_mode="local",
        qdrant_path=tmp_path / "qdrant_disk",
        sqlite_db_path=tmp_path / "registry.db",
    )

    app1 = create_app(settings)
    with TestClient(app1) as c1:
        r = c1.post(
            "/api/v1/documents/ingest",
            files=[("files", ("acme_security_policy.pdf", sample_pdfs["acme_security_policy.pdf"], "application/pdf"))],
        )
        assert r.status_code == 201

    # Re-instantiate app pointing at same disk directories
    app2 = create_app(settings)
    with TestClient(app2) as c2:
        ready = c2.get("/health/ready")
        assert ready.status_code == 200
        assert ready.json()["indexed_documents"] == 1
        assert ready.json()["indexed_vectors"] == 3

        q = c2.post(
            "/api/v1/query",
            json={"query": "How long are audit logs retained?"},
        )
        assert q.status_code == 200
        assert q.json()["grounded"] is True
        assert "365" in q.json()["answer"]

