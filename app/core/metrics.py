"""Thread-safe in-memory telemetry and Prometheus exposition metrics."""

from __future__ import annotations

from collections import Counter
from threading import Lock


class MetricsRegistry:
    """Tracks ingestion, retrieval, query, and citation verification metrics."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._ingestions: Counter[str] = Counter()
        self._chunks_indexed: int = 0
        self._documents_deleted: int = 0
        self._queries: Counter[tuple[str, str]] = Counter()
        self._query_ms_sum: float = 0.0
        self._query_ms_count: int = 0
        self._retrieval_ms_sum: float = 0.0
        self._retrieval_ms_count: int = 0
        self._citation_coverage_sum: float = 0.0
        self._citation_coverage_count: int = 0

    def record_ingestion(self, status: str, chunks_count: int = 0) -> None:
        with self._lock:
            self._ingestions[status] += 1
            self._chunks_indexed += max(0, chunks_count)

    def record_deletion(self) -> None:
        with self._lock:
            self._documents_deleted += 1

    def record_query(
        self,
        *,
        grounded: bool,
        abstained: bool,
        total_ms: float,
        retrieval_ms: float,
        citation_coverage: float,
    ) -> None:
        with self._lock:
            self._queries[(str(grounded).lower(), str(abstained).lower())] += 1
            self._query_ms_sum += max(0.0, total_ms)
            self._query_ms_count += 1
            self._retrieval_ms_sum += max(0.0, retrieval_ms)
            self._retrieval_ms_count += 1
            if not abstained:
                self._citation_coverage_sum += max(0.0, min(1.0, citation_coverage))
                self._citation_coverage_count += 1

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            avg_query_ms = (
                round(self._query_ms_sum / self._query_ms_count, 2)
                if self._query_ms_count
                else 0.0
            )
            avg_retrieval_ms = (
                round(self._retrieval_ms_sum / self._retrieval_ms_count, 2)
                if self._retrieval_ms_count
                else 0.0
            )
            avg_cov = (
                round(self._citation_coverage_sum / self._citation_coverage_count, 4)
                if self._citation_coverage_count
                else 0.0
            )
            return {
                "ingestions": dict(self._ingestions),
                "chunks_indexed_total": self._chunks_indexed,
                "documents_deleted_total": self._documents_deleted,
                "queries_total": sum(self._queries.values()),
                "queries_by_outcome": {
                    f"grounded={g},abstained={a}": count
                    for (g, a), count in self._queries.items()
                },
                "avg_query_ms": avg_query_ms,
                "avg_retrieval_ms": avg_retrieval_ms,
                "avg_citation_coverage": avg_cov,
            }

    def to_prometheus_text(self) -> str:
        """Render metrics in Prometheus text exposition format."""
        with self._lock:
            lines = [
                "# HELP rag_ingestions_total Total document ingestion outcomes.",
                "# TYPE rag_ingestions_total counter",
            ]
            for status, count in sorted(self._ingestions.items()):
                lines.append(f'rag_ingestions_total{{status="{status}"}} {count}')

            lines.extend(
                [
                    "# HELP rag_chunks_indexed_total Total chunks indexed into Qdrant.",
                    "# TYPE rag_chunks_indexed_total counter",
                    f"rag_chunks_indexed_total {self._chunks_indexed}",
                    "# HELP rag_documents_deleted_total Total documents deleted.",
                    "# TYPE rag_documents_deleted_total counter",
                    f"rag_documents_deleted_total {self._documents_deleted}",
                    "# HELP rag_queries_total Total RAG queries grouped by groundedness and abstention.",
                    "# TYPE rag_queries_total counter",
                ]
            )
            for (grounded, abstained), count in sorted(self._queries.items()):
                lines.append(
                    f'rag_queries_total{{grounded="{grounded}",abstained="{abstained}"}} {count}'
                )

            lines.extend(
                [
                    "# HELP rag_query_duration_ms_sum Sum of end-to-end query latencies in ms.",
                    "# TYPE rag_query_duration_ms_sum counter",
                    f"rag_query_duration_ms_sum {self._query_ms_sum:.3f}",
                    "# HELP rag_query_duration_ms_count Number of recorded query durations.",
                    "# TYPE rag_query_duration_ms_count counter",
                    f"rag_query_duration_ms_count {self._query_ms_count}",
                    "# HELP rag_retrieval_duration_ms_sum Sum of retrieval latencies in ms.",
                    "# TYPE rag_retrieval_duration_ms_sum counter",
                    f"rag_retrieval_duration_ms_sum {self._retrieval_ms_sum:.3f}",
                    "# HELP rag_retrieval_duration_ms_count Number of recorded retrieval durations.",
                    "# TYPE rag_retrieval_duration_ms_count counter",
                    f"rag_retrieval_duration_ms_count {self._retrieval_ms_count}",
                ]
            )
            return "\n".join(lines) + "\n"
