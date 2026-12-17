"""Health checks, readiness probes, JSON stats, and Prometheus metrics endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Response, status
from fastapi.responses import PlainTextResponse

from app.api.deps import ServiceContainer, get_container
from app.core.security import verify_api_key
from app.models.schemas import HealthResponse, ReadinessResponse

router = APIRouter(tags=["Observability"])


@router.get("/health/live", response_model=HealthResponse, summary="Liveness probe")
def liveness(container: ServiceContainer = Depends(get_container)) -> HealthResponse:
    """Confirm the FastAPI process is alive and serving requests."""
    return HealthResponse(
        status="ok",
        app_name=container.settings.app_name,
        version=container.settings.app_version,
        environment=container.settings.app_env,
    )


@router.get("/health/ready", response_model=ReadinessResponse, summary="Readiness probe")
def readiness(
    response: Response,
    container: ServiceContainer = Depends(get_container),
) -> ReadinessResponse:
    """Verify Qdrant collection and SQLite document registry connectivity."""
    qdrant_ok = container.vector_store.ping()
    registry_ok = container.registry.ping()
    ready = qdrant_ok and registry_ok
    if not ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return ReadinessResponse(
        status="ready" if ready else "degraded",
        qdrant_ok=qdrant_ok,
        registry_ok=registry_ok,
        qdrant_mode=container.settings.qdrant_mode,
        collection_name=container.settings.qdrant_collection_name,
        indexed_documents=container.registry.count_documents() if registry_ok else 0,
        indexed_vectors=container.vector_store.count_vectors() if qdrant_ok else 0,
        llm_provider=container.settings.llm_provider,
        embedding_provider=container.settings.embedding_provider,
        details={
            "hybrid_search_enabled": container.settings.hybrid_search_enabled,
            "strict_citation_mode": container.settings.strict_citation_mode,
        },
    )


@router.get(
    "/metrics",
    response_class=PlainTextResponse,
    summary="Prometheus metrics exposition",
)
def prometheus_metrics(container: ServiceContainer = Depends(get_container)) -> PlainTextResponse:
    """Expose operational metrics in Prometheus text exposition format."""
    return PlainTextResponse(
        content=container.metrics.to_prometheus_text(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@router.get(
    "/api/v1/stats",
    dependencies=[Depends(verify_api_key)],
    summary="Operational statistics",
)
def operational_stats(container: ServiceContainer = Depends(get_container)) -> dict[str, object]:
    """Return runtime counters, latency averages, and index inventory."""
    return {
        "indexed_documents": container.registry.count_documents(),
        "indexed_vectors": container.vector_store.count_vectors(),
        "metrics": container.metrics.snapshot(),
    }
