"""API key authentication helpers."""

from __future__ import annotations

import hmac

from fastapi import Request, Security
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer

from app.core.config import get_settings
from app.core.exceptions import AuthenticationError

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
_bearer_scheme = HTTPBearer(auto_error=False)


def verify_api_key(
    request: Request,
    api_key_header: str | None = Security(_api_key_header),
    bearer: HTTPAuthorizationCredentials | None = Security(_bearer_scheme),
) -> None:
    """Validate API key when API_KEYS is configured; no-op when unconfigured."""
    container = getattr(request.app.state, "container", None)
    settings = container.settings if container is not None else get_settings()
    if not settings.api_keys:
        return

    candidate = api_key_header or (bearer.credentials if bearer else None)
    if not candidate:
        raise AuthenticationError("Missing API key in X-API-Key or Authorization header.")

    if not any(hmac.compare_digest(candidate, valid) for valid in settings.api_keys):
        raise AuthenticationError("Invalid API key.")
