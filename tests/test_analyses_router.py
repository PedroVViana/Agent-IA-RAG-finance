"""Tests for the analyses router (app/routers/analyses.py).

Sprint 7 — Testing, Quality & Robustness.
"""

import pytest
from unittest.mock import MagicMock
from fastapi.testclient import TestClient

from app.dependencies import get_analysis_service, get_audit_logger
from app.main import app
from services.analysis_service import AnalysisService
from infrastructure.audit_logger import AuditLogger


# ---------------------------------------------------------------------------
# Tests for POST /analyses
# ---------------------------------------------------------------------------

class TestAnalysesEndpoint:
    """Tests covering the active /analyses route."""

    def test_analyses_success_returns_200(self, client: TestClient, mock_graph_result: dict) -> None:
        """POST /analyses returns HTTP 200 and a valid AnalysisAPIResponse with audit_file."""
        mock_service = MagicMock(spec=AnalysisService)
        mock_service.analyze_company.return_value = mock_graph_result

        mock_audit = MagicMock(spec=AuditLogger)
        mock_audit.save_analysis_audit.return_value = "logs/audits/analysis_test.json"

        # Use dependency overrides
        app.dependency_overrides[get_analysis_service] = lambda: mock_service
        app.dependency_overrides[get_audit_logger] = lambda: mock_audit

        try:
            response = client.post("/analyses", json={"company": "Petrobras"})
            assert response.status_code == 200
            body = response.json()

            assert "analysis_id" in body
            assert body["company"] == "Petrobras"
            assert body["status"] == "completed"
            assert body["financial_data"]["revenue"] == "R$ 500 bilhões"
            assert body["analysis"]["liquidity"] == "Alta"
            assert body["report"]["company"] == "Petrobras"
            assert body["errors"] == []
            assert isinstance(body["processing_time_seconds"], float)
            assert body["processing_time_seconds"] >= 0
            assert body["audit_file"] == "logs/audits/analysis_test.json"
        finally:
            app.dependency_overrides.clear()

    def test_analyses_completed_with_errors(self, client: TestClient) -> None:
        """POST /analyses returns completed_with_errors if pipeline reports errors."""
        mock_service = MagicMock(spec=AnalysisService)
        mock_service.analyze_company.return_value = {
            "company": "Petrobras",
            "errors": ["analysis_node failed: calculation overflow"],
        }

        mock_audit = MagicMock(spec=AuditLogger)
        mock_audit.save_analysis_audit.return_value = "logs/audits/analysis_test_err.json"

        app.dependency_overrides[get_analysis_service] = lambda: mock_service
        app.dependency_overrides[get_audit_logger] = lambda: mock_audit

        try:
            response = client.post("/analyses", json={"company": "Petrobras"})
            assert response.status_code == 200
            body = response.json()

            assert body["status"] == "completed_with_errors"
            assert len(body["errors"]) == 1
            assert "analysis_node failed" in body["errors"][0]
            assert body["analysis"] is None
            assert body["report"] is None
            assert body["audit_file"] == "logs/audits/analysis_test_err.json"
        finally:
            app.dependency_overrides.clear()

    def test_analyses_invalid_company_min_length(self, client: TestClient) -> None:
        """POST /analyses returns HTTP 422 for company name too short (<2 chars)."""
        response = client.post("/analyses", json={"company": "A"})
        assert response.status_code == 422

    def test_analyses_invalid_company_max_length(self, client: TestClient) -> None:
        """POST /analyses returns HTTP 422 for company name too long (>120 chars)."""
        response = client.post("/analyses", json={"company": "A" * 121})
        assert response.status_code == 422

    def test_analyses_missing_company_field(self, client: TestClient) -> None:
        """POST /analyses returns HTTP 422 when company field is missing."""
        response = client.post("/analyses", json={})
        assert response.status_code == 422

    def test_analyses_unexpected_error_returns_500_without_stacktrace(self, client: TestClient) -> None:
        """POST /analyses returns HTTP 500 without leaking stack traces on unexpected crash."""
        mock_service = MagicMock(spec=AnalysisService)
        mock_service.analyze_company.side_effect = Exception("Secret raw stack trace info")

        app.dependency_overrides[get_analysis_service] = lambda: mock_service

        try:
            response = client.post("/analyses", json={"company": "Petrobras"})
            assert response.status_code == 500
            body = response.json()
            assert "detail" in body
            assert body["detail"] == "Unexpected error while processing financial analysis."
            # Assert that raw exception message did not leak to response
            assert "Secret" not in str(body)
        finally:
            app.dependency_overrides.clear()

    def test_analyses_audit_failure_does_not_break_endpoint(self, client: TestClient, mock_graph_result: dict) -> None:
        """If AuditLogger raises an exception, the analysis must complete successfully with audit_file = null."""
        mock_service = MagicMock(spec=AnalysisService)
        mock_service.analyze_company.return_value = mock_graph_result

        mock_audit = MagicMock(spec=AuditLogger)
        mock_audit.save_analysis_audit.side_effect = Exception("File system write permission denied")

        app.dependency_overrides[get_analysis_service] = lambda: mock_service
        app.dependency_overrides[get_audit_logger] = lambda: mock_audit

        try:
            response = client.post("/analyses", json={"company": "Petrobras"})
            # Request should succeed (robust fallback)
            assert response.status_code == 200
            body = response.json()
            assert body["company"] == "Petrobras"
            # audit_file should be null/None due to failure
            assert body["audit_file"] is None
        finally:
            app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# Tests for legacy POST /analysis/mock
# ---------------------------------------------------------------------------

class TestLegacyAnalysisMockEndpoint:
    """Tests covering the legacy /analysis/mock route."""

    def test_legacy_endpoint_success_returns_200(self, client: TestClient, mock_graph_result: dict) -> None:
        """POST /analysis/mock returns HTTP 200 and legacy graph state response."""
        mock_service = MagicMock(spec=AnalysisService)
        mock_service.analyze_company.return_value = mock_graph_result

        app.dependency_overrides[get_analysis_service] = lambda: mock_service

        try:
            response = client.post("/analysis/mock", json={"company": "Petrobras"})
            assert response.status_code == 200
            body = response.json()

            # Verify it returns flat graph state directly, without UUID or processing time
            assert "company" in body
            assert "financial_data" in body
            assert "analysis" in body
            assert "report" in body
            assert "errors" in body
            assert "analysis_id" not in body
            assert "processing_time_seconds" not in body
        finally:
            app.dependency_overrides.clear()

    def test_legacy_endpoint_returns_422_for_missing_company(self, client: TestClient) -> None:
        """POST /analysis/mock returns HTTP 422 for empty request body."""
        response = client.post("/analysis/mock", json={})
        assert response.status_code == 422
