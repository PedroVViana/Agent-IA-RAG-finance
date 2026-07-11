"""Reusable test fixtures for the FinanceAI test suite.

Sprint 7 — Testing, Quality & Robustness.
"""

import pytest
from fastapi.testclient import TestClient

from app.main import app
from domain.schemas import ExecutiveReport, FinancialAnalysis, FinancialData


@pytest.fixture
def client() -> TestClient:
    """Fixture providing a FastAPI TestClient initialized with the global app instance."""
    return TestClient(app)


@pytest.fixture
def mock_financial_data() -> FinancialData:
    """Fixture providing a mock FinancialData schema instance."""
    return FinancialData(
        company="Petrobras",
        revenue="R$ 500 bilhões",
        profit="R$ 120 bilhões",
        debt="R$ 80 bilhões",
        equity="R$ 300 bilhões",
    )


@pytest.fixture
def mock_financial_analysis() -> FinancialAnalysis:
    """Fixture providing a mock FinancialAnalysis schema instance."""
    return FinancialAnalysis(
        liquidity="Alta",
        profitability="Alta",
        debt_level="Saudável",
        strengths=["Receita robusta", "Dívida sob controle"],
        risks=["Volatilidade de preços de commodities"],
    )


@pytest.fixture
def mock_executive_report(mock_financial_analysis: FinancialAnalysis) -> ExecutiveReport:
    """Fixture providing a mock ExecutiveReport schema instance."""
    return ExecutiveReport(
        company="Petrobras",
        summary="A Petrobras apresenta fundamentos sólidos no período analisado.",
        analysis=mock_financial_analysis,
        recommendations=["Manter estratégia operacional e monitorar preços."],
    )


@pytest.fixture
def mock_graph_result(
    mock_financial_data: FinancialData,
    mock_financial_analysis: FinancialAnalysis,
    mock_executive_report: ExecutiveReport,
) -> dict:
    """Fixture providing a mock LangGraph pipeline result state dictionary."""
    return {
        "company": "Petrobras",
        "financial_data": {
            "company": mock_financial_data.company,
            "revenue": mock_financial_data.revenue,
            "profit": mock_financial_data.profit,
            "debt": mock_financial_data.debt,
            "equity": mock_financial_data.equity,
        },
        "analysis": {
            "liquidity": mock_financial_analysis.liquidity,
            "profitability": mock_financial_analysis.profitability,
            "debt_level": mock_financial_analysis.debt_level,
            "strengths": mock_financial_analysis.strengths,
            "risks": mock_financial_analysis.risks,
        },
        "report": {
            "company": mock_executive_report.company,
            "summary": mock_executive_report.summary,
            "analysis": mock_executive_report.analysis.model_dump(),
            "recommendations": mock_executive_report.recommendations,
        },
        "errors": [],
    }
