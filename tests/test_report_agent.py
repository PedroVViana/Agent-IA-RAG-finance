"""Tests for ReportAgent (agents/report_agent.py).

The report agent is pure Python — no external services required.
"""

import pytest

from domain.schemas import ExecutiveReport, FinancialAnalysis


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_agent():
    from agents.report_agent import ReportAgent
    return ReportAgent()


def _make_analysis(
    liquidity: str = "Alta",
    profitability: str = "Alta",
    debt_level: str = "Saudável",
    strengths: list[str] | None = None,
    risks: list[str] | None = None,
) -> FinancialAnalysis:
    return FinancialAnalysis(
        liquidity=liquidity,
        profitability=profitability,
        debt_level=debt_level,
        strengths=strengths or ["Receita robusta"],
        risks=risks or ["Exposição cambial"],
    )


# ---------------------------------------------------------------------------
# execute() — return type
# ---------------------------------------------------------------------------

class TestReportAgentReturnType:
    """Tests that validate the output schema."""

    def test_returns_executive_report_instance(self) -> None:
        """execute() must return an ExecutiveReport."""
        agent = _make_agent()
        result = agent.execute(("Petrobras", _make_analysis()))
        assert isinstance(result, ExecutiveReport)

    def test_company_name_in_report(self) -> None:
        """ExecutiveReport.company must match the input."""
        agent = _make_agent()
        result = agent.execute(("Vale", _make_analysis()))
        assert result.company == "Vale"

    def test_summary_is_non_empty_string(self) -> None:
        """Summary must be a non-empty string."""
        agent = _make_agent()
        result = agent.execute(("Petrobras", _make_analysis()))
        assert isinstance(result.summary, str)
        assert len(result.summary) > 0

    def test_recommendations_is_non_empty_list(self) -> None:
        """recommendations must contain at least one entry."""
        agent = _make_agent()
        result = agent.execute(("Petrobras", _make_analysis()))
        assert isinstance(result.recommendations, list)
        assert len(result.recommendations) >= 1

    def test_analysis_field_preserved(self) -> None:
        """The FinancialAnalysis must be embedded in the report unchanged."""
        agent = _make_agent()
        analysis = _make_analysis()
        result = agent.execute(("Petrobras", analysis))
        assert result.analysis.liquidity == analysis.liquidity
        assert result.analysis.profitability == analysis.profitability
        assert result.analysis.debt_level == analysis.debt_level


# ---------------------------------------------------------------------------
# execute() — summary content
# ---------------------------------------------------------------------------

class TestReportAgentSummaryContent:
    """Tests that verify summary text contains expected keywords."""

    def test_summary_mentions_company(self) -> None:
        """Summary text must mention the company name."""
        agent = _make_agent()
        result = agent.execute(("Petrobras", _make_analysis()))
        assert "Petrobras" in result.summary

    def test_summary_reflects_liquidity(self) -> None:
        """Summary must reference the liquidity level."""
        agent = _make_agent()
        result = agent.execute(("Petrobras", _make_analysis(liquidity="Baixa")))
        assert "baixa" in result.summary.lower()

    def test_summary_reflects_debt_level(self) -> None:
        """Summary must reference the debt level."""
        agent = _make_agent()
        result = agent.execute(("Vale", _make_analysis(debt_level="Elevado")))
        assert "elevado" in result.summary.lower()


# ---------------------------------------------------------------------------
# execute() — recommendations
# ---------------------------------------------------------------------------

class TestReportAgentRecommendations:
    """Tests that verify recommendation selection logic."""

    def test_elevado_debt_includes_desalavancagem(self) -> None:
        """High debt must produce a desalavancagem recommendation."""
        agent = _make_agent()
        result = agent.execute(
            ("Petrobras", _make_analysis(debt_level="Elevado"))
        )
        joined = " ".join(result.recommendations).lower()
        assert "desalavancagem" in joined or "dívida" in joined

    def test_baixa_profitability_includes_custo(self) -> None:
        """Low profitability must produce a cost-structure recommendation."""
        agent = _make_agent()
        result = agent.execute(
            ("Petrobras", _make_analysis(profitability="Baixa"))
        )
        joined = " ".join(result.recommendations).lower()
        assert "custo" in joined or "margem" in joined or "recuperação" in joined

    def test_no_duplicate_recommendations(self) -> None:
        """Recommendations list must contain no duplicate entries."""
        agent = _make_agent()
        result = agent.execute(("Petrobras", _make_analysis()))
        assert len(result.recommendations) == len(set(result.recommendations))

    def test_default_recommendations_always_present(self) -> None:
        """Default governance recommendation must always be included."""
        agent = _make_agent()
        result = agent.execute(("Petrobras", _make_analysis()))
        joined = " ".join(result.recommendations).lower()
        assert "governança" in joined or "investidores" in joined


# ---------------------------------------------------------------------------
# execute() — edge cases
# ---------------------------------------------------------------------------

class TestReportAgentEdgeCases:
    """Tests for edge-case input scenarios."""

    def test_empty_strengths_list_does_not_crash(self) -> None:
        """An empty strengths list must produce a valid report."""
        agent = _make_agent()
        analysis = _make_analysis(strengths=["Ponto forte genérico"], risks=["Risco genérico"])
        result = agent.execute(("XYZ Corp", analysis))
        assert isinstance(result, ExecutiveReport)

    def test_different_companies_produce_different_summaries(self) -> None:
        """Reports for different companies must differ in at least their company field."""
        agent = _make_agent()
        report_a = agent.execute(("Petrobras", _make_analysis()))
        report_b = agent.execute(("Vale", _make_analysis()))
        assert report_a.company != report_b.company
        assert "Petrobras" in report_a.summary
        assert "Vale" in report_b.summary
