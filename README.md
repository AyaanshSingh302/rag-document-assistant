# Production RAG Document Assistant

A production-grade **Retrieval-Augmented Generation (RAG)** API built with **FastAPI**, **LangChain**, **Qdrant**, and **PyPDF** that ingests PDF documents, indexes provenance-enriched chunks using hybrid dense + sparse vector search, and answers questions with **strict, post-verified source citations** and automatic abstention guardrails.

---

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [Core Technologies Used](#core-technologies-used)
- [Capabilities](#capabilities)
- [Project Structure](#project-structure)
- [Installation Steps](#installation-steps)
- [Configuration](#configuration)
- [API Reference & Examples](#api-reference--examples)
- [Strict Source Citations & Grounding Guardrails](#strict-source-citations--grounding-guardrails)
- [Evaluation & Testing](#evaluation--testing)
- [Production Deployment Notes](#production-deployment-notes)

---

## Architecture Overview

```mermaid
flowchart LR
    PDF["PDF Upload (Multipart)"] --> VAL["Validator & PyPDF Extractor"]
    VAL --> DEDUP["SQLite Registry (SHA-256 Dedup)"]
    VAL --> CHUNK["LangChain RecursiveCharacterTextSplitter"]
    CHUNK --> EMB["Dense Embeddings + Sparse BM25 Vectorizer"]
    EMB --> QDRANT[("Qdrant Vector DB (dense + sparse)")]

    Q["User Query + Filters"] --> RET["HybridQdrantRetriever (Dense + Sparse + RRF + MMR)"]
    QDRANT --> RET
    RET --> GATE{"Relevance >= MIN_RELEVANCE_SCORE?"}
    GATE -- No --> ABSTAIN["Strict Abstention (0 Citations)"]
    GATE -- Yes --> PROMPT["XML-Isolated Prompt + ChatModel (LCEL)"]
    PROMPT --> VERIFY["CitationVerifier (Parse, Strip Invalid, Faithfulness)"]
    VERIFY --> RESP["Verified Answer + Citations + Metrics"]
```

---

## Core Technologies Used

| Layer | Technology | Role in System |
| :--- | :--- | :--- |
| **API & Runtime** | **FastAPI** + **Uvicorn** | Async REST endpoints, SSE token streaming, OpenAPI docs, lifespan resource wiring, request correlation middleware |
| **RAG Orchestration** | **LangChain** (`langchain-core`, `langchain-text-splitters`, `langchain-openai`) | `Document` model, `RecursiveCharacterTextSplitter`, `BaseRetriever`, `Embeddings`, `BaseChatModel`, `ChatPromptTemplate`, LCEL chains (`prompt \| llm \| parser`) |
| **Vector Database** | **Qdrant** (`qdrant-client`) | Named **dense** semantic vectors + **sparse** lexical vectors, metadata payload filtering (`namespace`, `tags`, `document_id`, `page_number`), atomic document deletion, embedded local disk, in-memory, or remote server modes |
| **PDF Parsing** | **PyPDF** (`pypdf`) | Page-by-page extraction, encrypted PDF detection, de-hyphenation, empty/scanned-page detection |
| **Metadata Registry** | **SQLite (WAL Mode)** | Persistent document inventory, SHA-256 deduplication per namespace, chunk/page bookkeeping |
| **Validation & Config** | **Pydantic v2** + **Pydantic Settings** | Typed request/response schemas and environment-driven configuration |
| **Token Accounting** | **tiktoken** (with offline fallback) | Context-window token budgeting during MMR reranking |
| **Testing & Evals** | **pytest** + **pytest-asyncio** | Automated unit/integration tests and benchmark evaluation harness (`evals/evaluator.py`) |

---

## Capabilities

1. **Hardened PDF Ingestion & Lifecycle CRUD**
   - Single or batch PDF upload (`POST /api/v1/documents/ingest`) with `%PDF-` magic-byte verification, byte-size enforcement (`MAX_FILE_SIZE_MB`), sanitized filenames, and encrypted/scanned-PDF error reporting.
   - **SHA-256 Deduplication** scoped by `namespace` with configurable policy: `skip`, `overwrite` (atomically replaces existing vectors), or `error` (`409 Conflict`).
   - Full document management: paginated listing, metadata lookup, chunk inspection (`char_start`, `char_end`, `page_number`, `section_title`), and atomic deletion from both Qdrant and SQLite.

2. **Provenance-Preserving Chunking**
   - Splits extracted pages using LangChain's `RecursiveCharacterTextSplitter` while tracking exact `page_number` (1-indexed), `chunk_index`, character offsets (`char_start`, `char_end`), heuristic `section_title`, and `token_count`.

3. **Hybrid Retrieval + RRF + MMR Reranking**
   - Executes parallel **dense** semantic vector search and **sparse** BM25-weighted lexical search in Qdrant.
   - Fuses candidate rankings using **Reciprocal Rank Fusion (RRF)** and computes calibrated relevance scores in `[0, 1]` (preventing rank-only scores from masking irrelevant queries).
   - Applies **Maximal Marginal Relevance (MMR)** reranking within `MAX_CONTEXT_TOKENS` to minimize redundant chunks.
   - Supports fine-grained metadata filters (`document_ids`, `filenames`, `namespace`, `tags`, `page_numbers`) and exposes a diagnostic `POST /api/v1/retrieve` endpoint.

4. **Strict Source Citations & Anti-Hallucination Guardrails**
   - Pre-generation relevance gate short-circuits before calling the LLM if the top chunk relevance falls below `MIN_RELEVANCE_SCORE`.
   - XML tag isolation (`<context>...</context>`, `<question>...</question>`) defends against prompt injection embedded in PDFs.
   - Post-generation `CitationVerifier` normalizes citations, strips hallucinated/out-of-range markers (e.g. `[99]`), computes sentence-level **citation coverage** and **faithfulness**, checks numeric consistency, and blocks unverified responses under `STRICT_CITATION_MODE=true`.

5. **Dual Provider Architecture (Zero-Key Local Mode + OpenAI-Compatible Mode)**
   - **Local Mode (`local`, default)**: Deterministic signed multi-granularity hash-ngram embeddings + offline extractive grounded `BaseChatModel` so the entire pipeline runs locally and in CI with **zero external API keys**.
   - **OpenAI-Compatible Mode (`openai`)**: Plug-and-play `ChatOpenAI` and `OpenAIEmbeddings` supporting OpenAI, Azure/LiteLLM, vLLM, and Ollama via `OPENAI_BASE_URL`.

6. **Streaming SSE, Observability & Security**
   - Server-Sent Events (`POST /api/v1/query/stream`) streaming `retrieval`, `token`, and verified `done` events.
   - Structured JSON logging with `X-Request-ID` correlation IDs and `X-Process-Time-Ms` headers.
   - Liveness (`/health/live`), readiness (`/health/ready`), JSON operational stats (`/api/v1/stats`), and Prometheus exposition (`/metrics`).
   - Optional constant-time API key authentication (`API_KEYS`) supporting `X-API-Key` and `Authorization: Bearer`.

---

## Project Structure

```text
rag-document-assistant/
├── .env.example                 # Documented environment variable defaults
├── .gitignore
├── Dockerfile                   # Multi-stage non-root production image
├── docker-compose.yml           # Qdrant server + FastAPI RAG API stack
├── Makefile                     # Developer shortcuts (install, dev, test, eval, docker)
├── pyproject.toml               # Project metadata, pytest, and ruff configuration
├── requirements.txt             # Runtime and test dependencies
├── README.md
├── app/
│   ├── __init__.py
│   ├── main.py                  # FastAPI factory, lifespan, middleware, error handlers
│   ├── api/
│   │   ├── __init__.py
│   │   ├── deps.py              # ServiceContainer & FastAPI dependency injection
│   │   └── v1/
│   │       ├── __init__.py
│   │       ├── documents.py     # Ingestion, list, metadata, chunk inspection, delete
│   │       ├── health.py        # Liveness, readiness, /metrics, /api/v1/stats
│   │       └── query.py         # /query, /query/stream (SSE), /retrieve
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py            # Typed Pydantic BaseSettings configuration
│   │   ├── exceptions.py        # Domain exceptions -> HTTP status envelopes
│   │   ├── logging.py           # JSON/console logging + X-Request-ID contextvar
│   │   ├── metrics.py           # Thread-safe metrics + Prometheus formatter
│   │   └── security.py          # Constant-time API key verification
│   ├── db/
│   │   ├── __init__.py
│   │   ├── registry.py          # SQLite WAL document registry & SHA-256 index
│   │   └── vector_store.py      # Qdrant dense+sparse hybrid vector repository
│   ├── models/
│   │   ├── __init__.py
│   │   └── schemas.py           # Pydantic v2 API & citation contracts
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── chunker.py           # LangChain text splitter + provenance + token counter
│   │   ├── citation.py          # CitationVerifier, quote extraction, faithfulness & gate
│   │   ├── embeddings.py        # LocalHashEmbeddings, OpenAIEmbeddings, SparseBM25Vectorizer
│   │   ├── llm.py               # LocalGroundedChatModel & ChatOpenAI factory
│   │   ├── prompts.py           # Prompt-injection-resistant ChatPromptTemplate
│   │   └── retriever.py         # HybridQdrantRetriever (BaseRetriever + RRF + MMR)
│   └── services/
│       ├── __init__.py
│       ├── ingestion.py         # PDF validation, parsing, deduplication & indexing
│       └── query.py             # End-to-end RAG query & SSE streaming service
├── evals/
│   ├── __init__.py
│   ├── dataset.json             # Answerable & unanswerable RAG benchmark queries
│   └── evaluator.py             # Recall@K, citation precision, faithfulness, abstention
├── scripts/
│   ├── pdf_builder.py           # Pure-Python valid PDF 1.4 generator & sample texts
│   ├── generate_sample_pdfs.py  # Writes sample PDFs to docs/samples/
│   ├── demo_e2e.py              # Self-contained end-to-end smoke demo
│   └── evaluate.py              # CLI runner for evals/dataset.json
└── tests/
    ├── __init__.py
    ├── conftest.py              # Isolated memory Qdrant + temp SQLite fixtures
    ├── test_chunking_and_retrieval.py
    ├── test_citations_and_query.py
    ├── test_eval_metrics.py
    ├── test_health_and_auth.py
    └── test_ingestion.py
```

---

## Installation Steps

### Prerequisites

- **Python 3.11+** (verified on Python 3.13.1)
- **Docker & Docker Compose** (optional, for running the containerized API + standalone Qdrant server)

### Option 1: Local Python Setup (Zero External Services Required)

Qdrant runs natively in embedded persistent local disk mode (`QDRANT_MODE=local`, storing vectors in `./data/qdrant`) and the default `local` provider runs without needing an OpenAI API key.

```bash
# 1. Navigate into the project directory
cd rag-document-assistant

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Create local environment configuration
cp .env.example .env

# 5. (Optional) Generate sample PDFs in docs/samples/
python scripts/generate_sample_pdfs.py

# 6. Start the FastAPI server
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Interactive OpenAPI documentation is available at `http://localhost:8000/docs`.

### Option 2: Docker Compose (Standalone Qdrant + FastAPI)

```bash
# Copy configuration and optionally set LLM_PROVIDER=openai and OPENAI_API_KEY
cp .env.example .env

# Start Qdrant and the FastAPI service
docker compose up --build -d

# Verify readiness
curl -s http://localhost:8000/health/ready | python3 -m json.tool
```

To enable OpenAI (or an OpenAI-compatible server like Ollama/vLLM) with Docker Compose:

```bash
LLM_PROVIDER=openai \
EMBEDDING_PROVIDER=openai \
OPENAI_API_KEY=sk-your-key \
EMBEDDING_DIMENSIONS=1536 \
QDRANT_COLLECTION_NAME=rag_documents_openai \
docker compose up --build -d
```

---

## Configuration

All settings are loaded from environment variables or `.env` via `app/core/config.py`.

| Variable | Default | Description |
| :--- | :--- | :--- |
| `QDRANT_MODE` | `local` | `local` (embedded disk), `memory` (ephemeral), or `remote` (Qdrant server) |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant server URL when `QDRANT_MODE=remote` |
| `QDRANT_COLLECTION_NAME` | `rag_documents` | Target Qdrant collection name |
| `LLM_PROVIDER` | `local` | `local` (extractive grounded) or `openai` (OpenAI / compatible) |
| `EMBEDDING_PROVIDER` | `local` | `local` (384-d hash-ngram) or `openai` |
| `OPENAI_API_KEY` | `""` | API key for OpenAI / compatible endpoint |
| `OPENAI_BASE_URL` | `""` | Optional custom base URL (e.g. `http://localhost:11434/v1` for Ollama) |
| `OPENAI_CHAT_MODEL` | `gpt-4o-mini` | Chat model identifier |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model identifier |
| `EMBEDDING_DIMENSIONS` | `384` | Vector dimensionality (use `1536` for `text-embedding-3-small`) |
| `CHUNK_SIZE` | `900` | Maximum characters per chunk |
| `CHUNK_OVERLAP` | `180` | Overlap characters between adjacent chunks |
| `MAX_FILE_SIZE_MB` | `25` | Maximum uploaded PDF size in megabytes |
| `HYBRID_SEARCH_ENABLED` | `true` | Combine dense cosine + sparse lexical vectors via RRF |
| `HYBRID_ALPHA` | `0.65` | Weight of dense similarity vs sparse similarity in calibrated relevance |
| `RETRIEVAL_TOP_K` | `8` | Candidate chunks fetched per search index |
| `RERANK_TOP_K` | `5` | Maximum chunks retained after MMR reranking |
| `MIN_RELEVANCE_SCORE` | `0.18` | Minimum calibrated score required before invoking the LLM |
| `STRICT_CITATION_MODE` | `true` | Enforce inline citation coverage and faithfulness thresholds |
| `MIN_FAITHFULNESS_SCORE` | `0.15` | Minimum lexical/numeric grounding overlap required for cited sentences |
| `API_KEYS` | `""` | Comma-separated API keys (`X-API-Key` / `Bearer`); empty disables auth |

---

## API Reference & Examples

### Endpoints Summary

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/health/live` | Process liveness probe |
| `GET` | `/health/ready` | Qdrant + SQLite readiness probe with vector/document counts |
| `GET` | `/metrics` | Prometheus text exposition metrics |
| `GET` | `/api/v1/stats` | JSON operational counters and average latencies |
| `POST` | `/api/v1/documents/ingest` | Ingest one or more PDF files with namespace, tags, and dedup policy |
| `GET` | `/api/v1/documents` | Paginated list of ingested PDFs |
| `GET` | `/api/v1/documents/{document_id}` | Metadata for a single document |
| `GET` | `/api/v1/documents/{document_id}/chunks` | Inspect chunks and provenance offsets |
| `DELETE` | `/api/v1/documents/{document_id}` | Delete document metadata and Qdrant vectors |
| `POST` | `/api/v1/retrieve` | Hybrid retrieval + MMR diagnostic endpoint (no LLM call) |
| `POST` | `/api/v1/query` | Synchronous RAG query with strict source citations |
| `POST` | `/api/v1/query/stream` | Server-Sent Events (SSE) streaming RAG query |

### Example Workflow (`curl`)

#### 1. Ingest Sample PDFs

```bash
curl -X POST http://localhost:8000/api/v1/documents/ingest \
  -F "files=@docs/samples/acme_security_policy.pdf" \
  -F "files=@docs/samples/platform_architecture_guide.pdf" \
  -F "namespace=enterprise" \
  -F 'tags_json={"department":"security"}' \
  -F "dedup_policy=skip"
```

#### 2. Query with Strict Citations & Metadata Filters

```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What encryption standard and key rotation schedule are required?",
    "filters": {
      "namespace": "enterprise",
      "tags": {"department": "security"}
    }
  }'
```

Sample response:

```json
{
  "request_id": "6f8ceb3c-ecc8-4097-90a8-51bc35b72954",
  "query": "What encryption standard and key rotation schedule are required?",
  "answer": "Cryptographic master keys managed in AWS KMS or FIPS 140-3 Level 3 HSMs must undergo automated key rotation every 90 days [1]. All customer documents, vector payloads, and relational metadata stored at rest must be encrypted using AES-256-GCM with envelope encryption [1].",
  "citations": [
    {
      "citation_id": 1,
      "document_id": "3cc2c0a9-c194-4fd8-8740-d72235fba63c",
      "filename": "acme_security_policy.pdf",
      "page_number": 1,
      "chunk_index": 0,
      "section_title": "1. Data Encryption & Key Management",
      "score": 0.2303,
      "quote_excerpt": "Cryptographic master keys managed in AWS KMS or FIPS 140-3 Level 3 HSMs must undergo automated key rotation every 90 days.",
      "char_start": 0,
      "char_end": 451
    }
  ],
  "grounded": true,
  "abstained": false,
  "verification": {
    "grounded": true,
    "abstained": false,
    "citation_coverage": 1.0,
    "faithfulness_score": 1.0,
    "valid_citation_ids": [1],
    "removed_invalid_citations": [],
    "uncited_sentence_count": 0,
    "warnings": []
  },
  "latency": {
    "retrieval_ms": 0.79,
    "rerank_ms": 1.16,
    "generation_ms": 4.73,
    "verification_ms": 0.28,
    "total_ms": 6.99
  }
}
```

#### 3. Stream Tokens via SSE

```bash
curl -N -X POST http://localhost:8000/api/v1/query/stream \
  -H "Content-Type: application/json" \
  -d '{"query": "How long are audit logs retained?"}'
```

Events emitted:
- `event: retrieval` — ranked chunks and retrieval latency
- `event: token` — incremental answer tokens
- `event: done` — complete `QueryResponse` after `CitationVerifier` validation

---

## Strict Source Citations & Grounding Guardrails

The citation subsystem (`app/rag/citation.py`) enforces four verification layers on every query:

1. **Relevance Threshold Gate**: Before calling the LLM, if no chunk reaches `MIN_RELEVANCE_SCORE` (default `0.18`), the pipeline short-circuits and returns `abstained: true`, `grounded: false`, `citations: []`.
2. **Citation Normalization & Hallucination Stripping**: Expands `[1, 2]` or `[Source 1]` to canonical `[1][2]` markers and removes out-of-range indices (e.g., `[99]`), logging them in `verification.removed_invalid_citations`.
3. **Sentence-Level Coverage & Faithfulness Scoring**: Splits the answer into substantive sentences, measures `citation_coverage` (fraction of sentences with valid `[n]` citations), and computes lexical + numeric alignment (`faithfulness_score`) against the cited chunk text(s).
4. **Strict Guardrail Enforcement**: When `STRICT_CITATION_MODE=true`, answers without valid inline citations, below `0.50` citation coverage, or below `MIN_FAITHFULNESS_SCORE` are rejected and replaced with the configured abstention message.

---

## Evaluation & Testing

Run the automated test suite:

```bash
pytest -v
```

Run the standalone end-to-end demo:

```bash
python scripts/demo_e2e.py
```

Run the RAG evaluation harness (`evals/dataset.json`):

```bash
python scripts/evaluate.py
```

The evaluator measures:
- **Context Recall@K**: Whether expected `(filename, page_number)` sources are retrieved.
- **Citation Precision**: Whether returned citations match expected authoritative pages.
- **Term Recall**: Presence of required ground-truth facts in the answer.
- **Answerable Grounded Rate** & **Abstention Accuracy** across out-of-scope queries.
- **Citation Coverage**, **Faithfulness Score**, and **Average Latency**.

---

## Production Deployment Notes

- **Vector Database Scaling**: Switch `QDRANT_MODE=remote` and point `QDRANT_URL` to a managed Qdrant Cloud cluster or HA Kubernetes StatefulSet (`qdrant_storage` volume backed by NVMe SSDs).
- **Relational Registry Scaling**: For multi-replica API pods behind a load balancer, replace SQLite (`app/db/registry.py`) with a shared PostgreSQL instance so document deduplication and metadata queries stay consistent across pods.
- **Scanned / Image PDFs**: PyPDF extracts embedded PDF text layers and flags pages without extractable text. For scanned PDFs, plug an OCR pre-processor (e.g., Tesseract / Unstructured / cloud Document AI) upstream of `PDFChunker.chunk_pages`.
- **LLM & Embedding Upgrade**: Configure `LLM_PROVIDER=openai` and `EMBEDDING_PROVIDER=openai` with `text-embedding-3-small` (`EMBEDDING_DIMENSIONS=1536`) and `gpt-4o-mini` (or an internal vLLM/Ollama `OPENAI_BASE_URL`) for neural semantic retrieval and synthesis.
