"""Tests for LangChain chunking provenance, hybrid retrieval, metadata filters, and MMR."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.rag.chunker import ExtractedPage, PDFChunker, TokenCounter
from scripts.pdf_builder import build_pdf_bytes


def test_chunker_preserves_offsets_pages_and_headings() -> None:
    page1_text = (
        "1. System Overview\n\n"
        + ("Distributed indexing replicates shard snapshots across availability zones. " * 12)
    ).strip()
    page2_text = (
        "2. Backup Policy\n\n"
        "Automated point-in-time recovery snapshots execute every 6 hours with 30-day retention."
    )
    chunker = PDFChunker(chunk_size=320, chunk_overlap=60, min_chunk_chars=25)
    docs = chunker.chunk_pages(
        [ExtractedPage(1, page1_text), ExtractedPage(2, page2_text)],
        document_id="doc-123",
        filename="arch.pdf",
        sha256="abc123",
        namespace="infra",
        tags={"env": "prod"},
    )

    assert len(docs) >= 3
    page1_docs = [d for d in docs if d.metadata["page_number"] == 1]
    page2_docs = [d for d in docs if d.metadata["page_number"] == 2]
    assert len(page1_docs) >= 2
    assert len(page2_docs) == 1

    for idx, doc in enumerate(docs):
        assert doc.metadata["chunk_index"] == idx
        assert doc.metadata["namespace"] == "infra"
        assert doc.metadata["tags"] == {"env": "prod"}
        page_src = page1_text if doc.metadata["page_number"] == 1 else page2_text
        start = doc.metadata["char_start"]
        end = doc.metadata["char_end"]
        assert page_src[start:end] == doc.page_content

    assert page1_docs[0].metadata["section_title"] == "1. System Overview"
    assert page2_docs[0].metadata["section_title"] == "2. Backup Policy"


def test_token_counter_fallback_does_not_fail_offline() -> None:
    counter = TokenCounter(encoding_name="cl100k_base")
    assert counter.count("") == 0
    assert counter.count("Production RAG API with Qdrant citations") >= 5


def test_hybrid_retrieval_and_metadata_filtering(
    client: TestClient,
    sample_pdfs: dict[str, bytes],
) -> None:
    # Ingest two PDFs with distinct namespaces and tags
    r1 = client.post(
        "/api/v1/documents/ingest",
        files=[("files", ("acme_security_policy.pdf", sample_pdfs["acme_security_policy.pdf"], "application/pdf"))],
        data={"namespace": "corp", "tags_json": '{"domain":"security"}'},
    )
    assert r1.status_code == 201
    sec_doc_id = r1.json()["results"][0]["document_id"]

    r2 = client.post(
        "/api/v1/documents/ingest",
        files=[("files", ("platform_architecture_guide.pdf", sample_pdfs["platform_architecture_guide.pdf"], "application/pdf"))],
        data={"namespace": "corp", "tags_json": '{"domain":"architecture"}'},
    )
    assert r2.status_code == 201

    # Ingest a third document in a separate namespace
    extra_pdf = build_pdf_bytes(["AES-256-GCM is disabled in legacy sandbox environments."])
    client.post(
        "/api/v1/documents/ingest",
        files=[("files", ("legacy.pdf", extra_pdf, "application/pdf"))],
        data={"namespace": "legacy"},
    )

    # Filter by namespace + tags
    resp = client.post(
        "/api/v1/retrieve",
        json={
            "query": "AES-256-GCM key rotation 90 days",
            "hybrid_search": True,
            "filters": {
                "namespace": "corp",
                "tags": {"domain": "security"},
                "page_numbers": [1],
            },
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["hybrid_search"] is True
    assert len(body["chunks"]) >= 1
    top = body["chunks"][0]
    assert top["document_id"] == sec_doc_id
    assert top["filename"] == "acme_security_policy.pdf"
    assert top["page_number"] == 1
    assert top["dense_score"] > 0
    assert top["sparse_score"] > 0
    assert top["rrf_score"] > 0
    assert all(c["filename"] == "acme_security_policy.pdf" for c in body["chunks"])
