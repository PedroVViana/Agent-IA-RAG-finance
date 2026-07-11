"""Tests for the health router (app/routers/health.py).

Sprint 7 — Testing, Quality & Robustness.
"""

from fastapi.testclient import TestClient
from app.config import settings


class TestHealthRouterEndpoints:
    """Tests covering health and root routes using shared client fixture."""

    def test_root_endpoint_returns_200(self, client: TestClient) -> None:
        """GET / must return HTTP 200."""
        response = client.get("/")
        assert response.status_code == 200
        assert response.json() == {"message": "FinanceAI API"}

    def test_health_endpoint_returns_200(self, client: TestClient) -> None:
        """GET /health must return HTTP 200 and valid health schema."""
        response = client.get("/health")
        assert response.status_code == 200
        body = response.json()

        assert body["status"] == "healthy"
        assert body["service"] == settings.PROJECT_NAME
        assert body["version"] == settings.VERSION
        assert body["environment"] == settings.ENVIRONMENT
