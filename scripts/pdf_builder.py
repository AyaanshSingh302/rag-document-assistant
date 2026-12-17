"""Pure-Python PDF 1.4 builder for sample documents, demos, and automated tests."""

from __future__ import annotations

import textwrap
from pathlib import Path


def _escape_pdf_text(text: str) -> str:
    safe = text.encode("latin-1", errors="replace").decode("latin-1")
    return safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_pdf_bytes(pages: list[str], *, wrap_width: int = 86) -> bytes:
    """Create a standards-compliant multi-page PDF 1.4 binary payload readable by pypdf."""
    if not pages:
        raise ValueError("pages must contain at least one page.")

    objects: list[bytes] = []

    # 1: Catalog, 2: Pages, 3: Helvetica Font
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")

    page_obj_ids: list[int] = []
    next_id = 4
    page_entries: list[tuple[int, int, bytes]] = []

    for page_text in pages:
        wrapped_lines: list[str] = []
        for raw_line in page_text.splitlines():
            stripped = raw_line.rstrip()
            if not stripped:
                wrapped_lines.append("")
                continue
            wrapped_lines.extend(textwrap.wrap(stripped, width=wrap_width) or [""])

        stream_cmds = ["BT", "/F1 11 Tf", "54 740 Td", "15 TL"]
        for line in wrapped_lines[:44]:
            if line:
                stream_cmds.append(f"({_escape_pdf_text(line)}) Tj T*")
            else:
                stream_cmds.append("T*")
        stream_cmds.append("ET")
        stream_bytes = ("\n".join(stream_cmds) + "\n").encode("latin-1")

        page_id = next_id
        content_id = next_id + 1
        next_id += 2
        page_obj_ids.append(page_id)
        page_entries.append((page_id, content_id, stream_bytes))

    kids_ref = " ".join(f"{pid} 0 R" for pid in page_obj_ids)
    objects.append(
        f"2 0 obj\n<< /Type /Pages /Kids [{kids_ref}] /Count {len(page_obj_ids)} >>\nendobj\n".encode(
            "latin-1"
        )
    )
    objects.append(
        b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
    )

    for page_id, content_id, stream_bytes in page_entries:
        objects.append(
            (
                f"{page_id} 0 obj\n"
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> "
                f"/Contents {content_id} 0 R >>\nendobj\n"
            ).encode("latin-1")
        )
        objects.append(
            (
                f"{content_id} 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("latin-1")
                + stream_bytes
                + b"endstream\nendobj\n"
            )
        )

    buf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(len(buf))
        buf.extend(obj)

    xref_pos = len(buf)
    total_objs = len(offsets)
    buf.extend(f"xref\n0 {total_objs}\n".encode("latin-1"))
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))

    buf.extend(
        (
            f"trailer\n<< /Size {total_objs} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("latin-1")
    )
    return bytes(buf)


SAMPLE_DOCUMENTS: dict[str, list[str]] = {
    "acme_security_policy.pdf": [
        (
            "1. Data Encryption & Key Management\n\n"
            "All customer documents, vector payloads, and relational metadata stored at rest "
            "must be encrypted using AES-256-GCM with envelope encryption. All network traffic "
            "between API gateways, worker nodes, and Qdrant clusters must enforce TLS 1.3.\n\n"
            "Cryptographic master keys managed in AWS KMS or FIPS 140-3 Level 3 HSMs must undergo "
            "automated key rotation every 90 days. Unencrypted storage volumes are strictly prohibited."
        ),
        (
            "2. Audit Logging & Retention\n\n"
            "Every document ingestion, deletion, and RAG query event generates a tamper-evident "
            "structured audit record stamped with a correlation X-Request-ID. Audit logs are "
            "retained for 365 days in immutable WORM storage.\n\n"
            "Personally identifiable information (PII) in query logs must be scrubbed prior to "
            "long-term archival, and SOC 2 Type II compliance reviews occur quarterly."
        ),
        (
            "3. Incident Response SLA\n\n"
            "Production Availability and Security Incidents follow tiered response SLAs. "
            "Severity-1 (P1) security incidents must be acknowledged by the on-call engineer within "
            "15 minutes of alert trigger.\n\n"
            "Affected enterprise customers receive formal notification within 4 hours, and a root-cause "
            "post-mortem report is published within 72 hours of incident resolution."
        ),
    ],
    "platform_architecture_guide.pdf": [
        (
            "1. Vector Indexing Pipeline\n\n"
            "The Document Assistant ingests multi-page PDF files using pypdf, normalizes line "
            "breaks and de-hyphenates wrapped words, and splits pages via LangChain's "
            "RecursiveCharacterTextSplitter using a default chunk size of 900 characters and "
            "180 characters of overlap.\n\n"
            "Each chunk preserves immutable provenance metadata including document_id, filename, "
            "page_number, chunk_index, char_start, char_end, and section_title. Chunks are indexed "
            "into Qdrant using both dense cosine vectors and sparse BM25 lexical vectors."
        ),
        (
            "2. Query & Citation Guardrails\n\n"
            "At query time, the HybridQdrantRetriever executes dense and sparse Qdrant searches "
            "and combines candidate rankings with Reciprocal Rank Fusion (RRF, k=60). Maximal "
            "Marginal Relevance (MMR) reranking selects diverse top-K chunks within the context "
            "token budget.\n\n"
            "Before invoking the LLM, a relevance gate checks the top calibrated score against "
            "MIN_RELEVANCE_SCORE (default 0.18). Post-generation, CitationVerifier validates every "
            "inline [n] marker, strips out-of-range citation IDs, scores faithfulness, and abstains "
            "when groundedness criteria are not satisfied."
        ),
    ],
}


def write_sample_pdfs(output_dir: Path) -> list[Path]:
    """Generate sample multi-page PDF files into output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for filename, pages in SAMPLE_DOCUMENTS.items():
        target = output_dir / filename
        target.write_bytes(build_pdf_bytes(pages))
        written.append(target)
    return written
