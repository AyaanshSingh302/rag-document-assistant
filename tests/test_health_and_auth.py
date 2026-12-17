"""Tests for liveness, readiness, Prometheus metrics, correlation headers, and API key auth."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app
from tests.conftest import build_test_settings


def test_health_and_metrics_endpoints(client: TestClient) -> None:
    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert root_resp.json()["docs"] == "/docs"

    live_resp = client.get("/health/live")
    assert live_resp.status_code == 200
    assert live_resp.json()["status"] == "ok"
    assert "X-Request-ID" in live_resp.headers
    assert "X-Process-Time-Ms" in live_resp.headers

    ready_resp = client.get("/health/ready", headers={"X-Request-ID": "req-custom-123"})
    assert ready_resp.status_code == 200
    assert ready_resp.headers["X-Request-ID"] == "req-custom-123"
    body = ready_resp.json()
    assert body["status"] == "ready"
    assert body["qdrant_ok"] is True
    assert body["registry_ok"] is True
    assert body["qdrant_mode"] == "memory"

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert "rag_queries_total" in metrics_resp.text

    stats_resp = client.get("/api/v1/stats")
    assert stats_resp.status_code == 200
    assert stats_resp.json()["indexed_documents"] == 0


def test_api_key_authentication_enforcement(tmp_path: Path) -> None:
    settings = build_test_settings(tmp_path, api_keys=["prod-secret-token-1"])
    app = create_app(settings)

    with TestClient(app) as auth_client:
        # Health probes remain reachable for container orchestrators
        assert auth_client.get("/health/live").status_code == 200
        assert auth_client.get("/health/ready").status_code == 200

        # Protected endpoints reject missing or wrong keys
        missing = auth_client.get("/api/v1/documents")
        assert missing.status_code == 401
        assert missing.json()["error_code"] == "unauthorized"

        wrong = auth_client.post(
            "/api/v1/query",
            json={"query": "test"},
            headers={"X-API-Key": "wrong-key"},
        )
        assert wrong.status_code == 401

        # X-API-Key and Bearer auth both succeed
        ok_header = auth_client.get(
            "/api/v1/documents",
            headers={"X-API-Key": "prod-secret-token-1"},
        )
        assert ok_header.status_code == 200

        ok_bearer = auth_client.get(
            "/api/v1/stats",
            headers={"Authorization": "Bearer prod-secret-token-1"},
        )
        assert ok_bearer.status_code == 200
