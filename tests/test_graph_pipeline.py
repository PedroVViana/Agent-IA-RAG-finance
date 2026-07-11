"""Tests for the LangGraph pipeline defined in graph/pipeline.py.

Sprint 4 — LangGraph Orchestration.
"""

import pytest
from unittest.mock import MagicMock

from domain.schemas import ExecutiveReport, FinancialAnalysis, FinancialData
from graph.pipeline import create_financial_pipeline, append_error
from graph.state import FinancialGraphState


# ---------------------------------------------------------------------------
# Helpers & Mocks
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


# ---------------------------------------------------------------------------
# Unit tests for helpers
# ---------------------------------------------------------------------------

def test_append_error() -> None:
    """append_error must add a new error to state["errors"] list."""
    state: FinancialGraphState = {"company": "Test", "errors": ["first error"]}
    new_state = append_error(state, "second error")
    assert new_state["errors"] == ["first error", "second error"]
    # Check immutability
    assert state["errors"] == ["first error"]


def test_append_error_when_errors_key_missing() -> None:
    """append_error must initialize state["errors"] if missing."""
    state: FinancialGraphState = {"company": "Test"}
    new_state = append_error(state, "first error")
    assert new_state["errors"] == ["first error"]


# ---------------------------------------------------------------------------
# Pipeline Node and Edge Tests
# ---------------------------------------------------------------------------

def test_pipeline_compiles_successfully() -> None:
    """create_financial_pipeline must return a compiled LangGraph runner."""
    researcher = _make_mock_researcher()
    analyst = _make_mock_analyst()
    reporter = _make_mock_reporter()

    pipeline = create_financial_pipeline(
        researcher_agent=researcher,
        analyst_agent=analyst,
        report_agent=reporter,
    )
    assert pipeline is not None
    assert hasattr(pipeline, "invoke")


def test_pipeline_execution_flow() -> None:
    """Pipeline must execute nodes sequentially and enrich state."""
    researcher = _make_mock_researcher()
    analyst = _make_mock_analyst()
    reporter = _make_mock_reporter()

    pipeline = create_financial_pipeline(
        researcher_agent=researcher,
        analyst_agent=analyst,
        report_agent=reporter,
    )

    initial_state: FinancialGraphState = {
        "company": "Petrobras",
        "errors": [],
    }

    result = pipeline.invoke(initial_state)

    assert result["company"] == "Petrobras"
    assert result["financial_data"]["revenue"] == "R$ 500 bilhões"
    assert result["analysis"]["liquidity"] == "Alta"
    assert result["report"]["summary"] == "A Petrobras apresenta fundamentos sólidos."
    assert result["errors"] == []

    # Verify order and parameter passing
    researcher.execute.assert_called_once_with("Petrobras")
    # Analyst received the serialised financial data parsed back to FinancialData
    analyst.execute.assert_called_once()
    passed_data = analyst.execute.call_args[0][0]
    assert isinstance(passed_data, FinancialData)
    assert passed_data.revenue == "R$ 500 bilhões"

    # Reporter received the analysis
    reporter.execute.assert_called_once()
    passed_reporter_arg = reporter.execute.call_args[0][0]
    assert passed_reporter_arg[0] == "Petrobras"
    assert isinstance(passed_reporter_arg[1], FinancialAnalysis)
    assert passed_reporter_arg[1].liquidity == "Alta"


def test_pipeline_graceful_degradation_on_research_failure() -> None:
    """If research_node fails, error is recorded and downstream nodes skip."""
    researcher = _make_mock_researcher()
    researcher.execute.side_effect = Exception("Database timeout")

    analyst = _make_mock_analyst()
    reporter = _make_mock_reporter()

    pipeline = create_financial_pipeline(
        researcher_agent=researcher,
        analyst_agent=analyst,
        report_agent=reporter,
    )

    initial_state: FinancialGraphState = {
        "company": "Petrobras",
        "errors": [],
    }

    result = pipeline.invoke(initial_state)

    assert result["company"] == "Petrobras"
    assert "financial_data" not in result
    assert "analysis" not in result
    assert "report" not in result
    
    # Check that error was registered
    assert len(result["errors"]) == 3  # research failed, analyst skipped, report skipped
    assert any("research_node failed: Database timeout" in err for err in result["errors"])
    assert any("analysis_node skipped" in err for err in result["errors"])
    assert any("report_node skipped" in err for err in result["errors"])

    # Analyst and reporter should not have been called since data was absent
    analyst.execute.assert_not_called()
    reporter.execute.assert_not_called()


def test_pipeline_graceful_degradation_on_analysis_failure() -> None:
    """If analysis_node fails, error is recorded and report_node is skipped."""
    researcher = _make_mock_researcher()
    analyst = _make_mock_analyst()
    analyst.execute.side_effect = Exception("Calculation overflow")

    reporter = _make_mock_reporter()

    pipeline = create_financial_pipeline(
        researcher_agent=researcher,
        analyst_agent=analyst,
        report_agent=reporter,
    )

    initial_state: FinancialGraphState = {
        "company": "Petrobras",
        "errors": [],
    }

    result = pipeline.invoke(initial_state)

    assert result["company"] == "Petrobras"
    assert "financial_data" in result
    assert "analysis" not in result
    assert "report" not in result

    # Check errors
    assert len(result["errors"]) == 2  # analysis failed, report skipped
    assert any("analysis_node failed: Calculation overflow" in err for err in result["errors"])
    assert any("report_node skipped" in err for err in result["errors"])

    # Reporter should not have been called
    reporter.execute.assert_not_called()
