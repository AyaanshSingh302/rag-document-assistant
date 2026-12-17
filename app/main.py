"""FastAPI application factory, lifespan wiring, middleware, and exception handlers."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.deps import ServiceContainer
from app.api.v1 import documents, health, query
from app.core.config import Settings, get_settings
from app.core.exceptions import RagBaseError
from app.core.logging import configure_logging, request_id_ctx
from app.models.schemas import ErrorResponse

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure a FastAPI RAG Document Assistant application instance."""
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.log_level, resolved_settings.log_format)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        container = ServiceContainer.create(resolved_settings)
        application.state.container = container
        logger.info(
            "RAG Document Assistant started",
            extra={
                "app_env": resolved_settings.app_env,
                "qdrant_mode": resolved_settings.qdrant_mode,
                "llm_provider": resolved_settings.llm_provider,
                "embedding_provider": resolved_settings.embedding_provider,
            },
        )
        try:
            yield
        finally:
            container.close()
            logger.info("RAG Document Assistant stopped")

    app = FastAPI(
        title="Production RAG Document Assistant",
        version=resolved_settings.app_version,
        description=(
            "Production Retrieval-Augmented Generation API powered by FastAPI, LangChain, "
            "Qdrant hybrid search (dense + sparse RRF), MMR reranking, and strict verifiable citations."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_context_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = req_id
        token = request_id_ctx.set(req_id)
        started = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            request_id_ctx.reset(token)

        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
        logger.info(
            "HTTP request completed",
            extra={
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": elapsed_ms,
                "request_id": req_id,
            },
        )
        return response

    @app.exception_handler(RagBaseError)
    async def handle_domain_error(request: Request, exc: RagBaseError) -> JSONResponse:
        req_id = getattr(request.state, "request_id", request_id_ctx.get("-"))
        payload = ErrorResponse(
            request_id=req_id,
            error_code=exc.error_code,
            message=exc.message,
            details=exc.details,
        )
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump())

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        req_id = getattr(request.state, "request_id", request_id_ctx.get("-"))
        payload = ErrorResponse(
            request_id=req_id,
            error_code="request_validation_error",
            message="Request validation failed.",
            details={"errors": exc.errors()},
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=payload.model_dump(),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        req_id = getattr(request.state, "request_id", request_id_ctx.get("-"))
        logger.exception("Unhandled exception", extra={"request_id": req_id})
        payload = ErrorResponse(
            request_id=req_id,
            error_code="internal_server_error",
            message="An unexpected internal error occurred.",
            details={"error_type": type(exc).__name__} if resolved_settings.app_env != "production" else {},
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=payload.model_dump(),
        )

    app.include_router(health.router)
    app.include_router(documents.router)
    app.include_router(query.router)

    @app.get("/", include_in_schema=False)
    def root() -> dict[str, str]:
        return {
            "service": resolved_settings.app_name,
            "version": resolved_settings.app_version,
            "docs": "/docs",
            "health": "/health/ready",
        }

    return app


app = create_app()
