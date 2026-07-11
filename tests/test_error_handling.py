"""Tests for error handling, exception schemas, and API leakage prevention.

Sprint 7 — Testing, Quality & Robustness.
"""

from unittest.mock import MagicMock
from fastapi.testclient import TestClient

from app.dependencies import get_analysis_service
from app.main import app
from domain.exceptions import ConfigurationException, FinanceAIException, InfrastructureException
from services.analysis_service import AnalysisService


def test_exceptions_can_be_instantiated() -> None:
    """Verify that configuration and infrastructure custom exceptions can be instantiated."""
    conf_exc = ConfigurationException("No key configured")
    assert isinstance(conf_exc, FinanceAIException)
    assert conf_exc.message == "No key configured"
    assert repr(conf_exc) == "ConfigurationException(message='No key configured')"

    infra_exc = InfrastructureException("DB connection refused")
    assert isinstance(infra_exc, FinanceAIException)
    assert infra_exc.message == "DB connection refused"
    assert repr(infra_exc) == "InfrastructureException(message='DB connection refused')"


def test_unexpected_exceptions_in_analyses_router_are_masked(client: TestClient) -> None:
    """The /analyses endpoint must mask unexpected exceptions with a clean HTTP 500 message."""
    mock_service = MagicMock(spec=AnalysisService)
    # Simulate a severe runtime crash
    mock_service.analyze_company.side_effect = ZeroDivisionError("division by zero at line 42")

    app.dependency_overrides[get_analysis_service] = lambda: mock_service

    try:
        response = client.post("/analyses", json={"company": "Petrobras"})
        assert response.status_code == 500
        
        body = response.json()
        assert "detail" in body
        # Message should be clean and not contain division by zero or traceback info
        assert body["detail"] == "Unexpected error while processing financial analysis."
        assert "division by zero" not in str(body)
    finally:
        app.dependency_overrides.clear()
