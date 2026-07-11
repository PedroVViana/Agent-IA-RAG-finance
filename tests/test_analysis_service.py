"""Tests for AnalysisService.

Sprint 7 — Testing, Quality & Robustness.
"""

import pytest
from unittest.mock import MagicMock

from domain.schemas import ExecutiveReport, FinancialAnalysis, FinancialData
from services.analysis_service import AnalysisService


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_mock_researcher(company: str = "Petrobras") -> MagicMock:
    mock = MagicMock()
    mock.execute.return_value = FinancialData(
        company=company,
        revenue="R$ 500 bilhões",
        profit="R$ 120 bilhões",
        debt="R$ 80 bilhões",
        equity="R$ 300 bilhões",
    )
    return mock


def _make_mock_analyst() -> MagicMock:
    mock = MagicMock()
    mock.execute.return_value = FinancialAnalysis(
        liquidity="Alta",
        profitability="Alta",
        debt_level="Saudável",
        strengths=["Receita robusta"],
        risks=["Exposição cambial"],
    )
    return mock


def _make_mock_reporter(company: str = "Petrobras") -> MagicMock:
    mock = MagicMock()
    mock.execute.return_value = ExecutiveReport(
        company=company,
        summary=f"A {company} apresenta fundamentos sólidos.",
        analysis=FinancialAnalysis(
            liquidity="Alta",
            profitability="Alta",
            debt_level="Saudável",
            strengths=["Receita robusta"],
            risks=["Exposição cambial"],
        ),
        recommendations=["Manter estratégia atual."],
    )
    return mock


def _make_service(
    company: str = "Petrobras",
    researcher: MagicMock | None = None,
    analyst: MagicMock | None = None,
    reporter: MagicMock | None = None,
):
    return AnalysisService(
        researcher=researcher or _make_mock_researcher(company),
        analyst=analyst or _make_mock_analyst(),
        reporter=reporter or _make_mock_reporter(company),
    )


# ---------------------------------------------------------------------------
# Test Cases
# ---------------------------------------------------------------------------

class TestAnalysisServiceChecks:
    """Verifies service orchestration checks under mock agents."""

    def test_returns_state_dict(self) -> None:
        """analyze_company must return a dictionary representing the state."""
        service = _make_service()
        result = service.analyze_company("Petrobras")
        assert isinstance(result, dict)
        assert "company" in result
        assert "financial_data" in result
        assert "analysis" in result
        assert "report" in result
        assert "errors" in result

    def test_propagates_errors(self) -> None:
        """analyze_company must propagate errors from nodes inside the state's errors list."""
        researcher = _make_mock_researcher()
        researcher.execute.side_effect = Exception("RAG service unavailable")

        service = _make_service(researcher=researcher)
        result = service.analyze_company("Petrobras")

        assert "errors" in result
        assert len(result["errors"]) > 0
        assert any("RAG service unavailable" in err for err in result["errors"])

    def test_does_not_generate_uuid(self) -> None:
        """The service layer must not pollute the business domain state with UUIDs."""
        service = _make_service()
        result = service.analyze_company("Petrobras")
        assert "analysis_id" not in result

    def test_does_not_measure_time(self) -> None:
        """The service layer must not contain execution timing metadata."""
        service = _make_service()
        result = service.analyze_company("Petrobras")
        assert "processing_time_seconds" not in result

    def test_each_agent_called_exactly_once(self) -> None:
        """Each agent must be called exactly once per pipeline run."""
        researcher = _make_mock_researcher()
        analyst = _make_mock_analyst()
        reporter = _make_mock_reporter()
        service = _make_service(researcher=researcher, analyst=analyst, reporter=reporter)
        service.analyze_company("Vale")
        assert researcher.execute.call_count == 1
        assert analyst.execute.call_count == 1
        assert reporter.execute.call_count == 1


class TestAnalysisServiceValidation:
    """Tests that validate input handling."""

    def test_empty_company_raises_value_error(self) -> None:
        """An empty company name must raise ValueError."""
        service = _make_service()
        with pytest.raises(ValueError, match="must not be empty"):
            service.analyze_company("   ")

    def test_whitespace_only_company_raises_value_error(self) -> None:
        """Whitespace-only company name must raise ValueError."""
        service = _make_service()
        with pytest.raises(ValueError, match="must not be empty"):
            service.analyze_company("")


class TestAnalysisServiceFullIntegration:
    """Integration-style tests using real agent instances (no API calls)."""

    def test_full_pipeline_petrobras(self) -> None:
        """End-to-end pipeline with real agents must return valid graph state."""
        from agents.researcher_agent import ResearcherAgent
        from agents.analyst_agent import AnalystAgent
        from agents.report_agent import ReportAgent

        service = AnalysisService(
            researcher=ResearcherAgent(use_rag=False),
            analyst=AnalystAgent(),
            reporter=ReportAgent(),
        )
        result = service.analyze_company("Petrobras")

        assert isinstance(result, dict)
        assert result["company"] == "Petrobras"
        report = result["report"]
        assert len(report["summary"]) > 0
        assert len(report["recommendations"]) >= 1
        assert report["analysis"]["liquidity"] in ("Alta", "Moderada", "Baixa", "Dados insuficientes")
