"""Domain exceptions and HTTP status mappings."""

from __future__ import annotations

from typing import Any


class RagBaseError(Exception):
    """Base exception for all application-level errors."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 500,
        error_code: str = "internal_error",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code
        self.details = details or {}


class DocumentValidationError(RagBaseError):
    """Raised when an uploaded PDF fails validation or has no extractable text."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            status_code=422,
            error_code="document_validation_error",
            details=details,
        )


class FileTooLargeError(RagBaseError):
    """Raised when an uploaded file exceeds the configured byte limit."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            status_code=413,
            error_code="file_too_large",
            details=details,
        )


class DuplicateDocumentError(RagBaseError):
    """Raised when a matching PDF checksum already exists and policy is 'error'."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            status_code=409,
            error_code="duplicate_document",
            details=details,
        )


class DocumentNotFoundError(RagBaseError):
    """Raised when a requested document ID does not exist."""

    def __init__(self, document_id: str) -> None:
        super().__init__(
            f"Document '{document_id}' was not found.",
            status_code=404,
            error_code="document_not_found",
            details={"document_id": document_id},
        )


class AuthenticationError(RagBaseError):
    """Raised when API key authentication fails."""

    def __init__(self, message: str = "Invalid or missing API key.") -> None:
        super().__init__(
            message,
            status_code=401,
            error_code="unauthorized",
        )


class ProviderConfigurationError(RagBaseError):
    """Raised when an LLM or embedding provider is misconfigured."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            status_code=503,
            error_code="provider_configuration_error",
            details=details,
        )


class VectorStoreError(RagBaseError):
    """Raised when Qdrant operations fail."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            status_code=503,
            error_code="vector_store_error",
            details=details,
        )


class UpstreamLLMError(RagBaseError):
    """Raised when the upstream chat or embedding API fails."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            status_code=502,
            error_code="upstream_llm_error",
            details=details,
        )
