"""Tests for domain Pydantic schemas (domain/schemas.py).

Sprint 7 — Testing, Quality & Robustness.
"""

import pytest
import uuid
from pydantic import ValidationError

from domain.schemas import (
    AnalysisAPIResponse,
    AnalysisRequest,
    HealthResponse,
)


class TestAnalysisRequestValidation:
    """Verifies that AnalysisRequest enforces length and existence constraints."""

    def test_accepts_valid_company(self) -> None:
        """AnalysisRequest must accept a company name with length between 2 and 120."""
        req = AnalysisRequest(company="OI")
        assert req.company == "OI"
        
        req_long = AnalysisRequest(company="A" * 120)
        assert req_long.company == "A" * 120

    def test_rejects_empty_or_whitespace_company(self) -> None:
        """AnalysisRequest must reject empty company name."""
        with pytest.raises(ValidationError):
            # Less than min_length=2
            AnalysisRequest(company="")

    def test_rejects_single_character_company(self) -> None:
        """AnalysisRequest must reject a single character company name (min_length=2)."""
        with pytest.raises(ValidationError):
            AnalysisRequest(company="A")

    def test_rejects_too_long_company(self) -> None:
        """AnalysisRequest must reject company names exceeding 120 characters."""
        with pytest.raises(ValidationError):
            AnalysisRequest(company="A" * 121)


class TestAnalysisAPIResponseValidation:
    """Verifies that AnalysisAPIResponse validates its schema attributes."""

    def test_valid_response_structure(self) -> None:
        """AnalysisAPIResponse must compile correctly with all required attributes."""
        analysis_id = uuid.uuid4()
        response = AnalysisAPIResponse(
            analysis_id=analysis_id,
            company="Petrobras",
            status="completed",
            financial_data={
                "company": "Petrobras",
                "revenue": "R$ 500 bilhões",
                "profit": "R$ 120 bilhões",
                "debt": "R$ 80 bilhões",
                "equity": "R$ 300 bilhões",
            },
            analysis={
                "liquidity": "Alta",
                "profitability": "Alta",
                "debt_level": "Saudável",
                "strengths": ["Receita robusta"],
                "risks": ["Exposição a câmbio"],
            },
            report={
                "company": "Petrobras",
                "summary": "A Petrobras apresenta fundamentos sólidos...",
                "analysis": {
                    "liquidity": "Alta",
                    "profitability": "Alta",
                    "debt_level": "Saudável",
                    "strengths": ["Receita robusta"],
                    "risks": ["Exposição a câmbio"],
                },
                "recommendations": ["Manter estratégia atual."],
            },
            errors=[],
            processing_time_seconds=0.088,
            audit_file="logs/audits/analysis_test.json",
        )
        assert response.analysis_id == analysis_id
        assert response.company == "Petrobras"
        assert response.status == "completed"
        assert response.processing_time_seconds == 0.088
        assert response.audit_file == "logs/audits/analysis_test.json"

    def test_missing_required_fields_raises_validation_error(self) -> None:
        """AnalysisAPIResponse must raise ValidationError if required fields are missing."""
        with pytest.raises(ValidationError):
            # missing analysis_id, company, status, processing_time_seconds
            AnalysisAPIResponse()


class TestHealthResponseValidation:
    """Verifies that HealthResponse validates its attributes."""

    def test_valid_health_response(self) -> None:
        """HealthResponse must validate correct fields."""
        health = HealthResponse(
            status="healthy",
            service="FinanceAI",
            version="1.0.0",
            environment="production",
        )
        assert health.status == "healthy"
        assert health.service == "FinanceAI"
        assert health.version == "1.0.0"
        assert health.environment == "production"

    def test_missing_health_fields_raises_error(self) -> None:
        """HealthResponse must raise error if fields are missing."""
        with pytest.raises(ValidationError):
            HealthResponse(status="healthy")
