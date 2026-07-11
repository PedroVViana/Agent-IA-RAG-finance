"""Tests for AnalystAgent (agents/analyst_agent.py).

The analyst is pure Python logic — no mocks needed for the core tests.
"""

import pytest

from domain.schemas import FinancialAnalysis, FinancialData


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_agent():
    from agents.analyst_agent import AnalystAgent
    return AnalystAgent()


def _make_data(
    company: str = "Petrobras",
    revenue: str | None = "R$ 500 bilhões",
    profit: str | None = "R$ 120 bilhões",
    debt: str | None = "R$ 80 bilhões",
    equity: str | None = "R$ 300 bilhões",
) -> FinancialData:
    return FinancialData(
        company=company,
        revenue=revenue,
        profit=profit,
        debt=debt,
        equity=equity,
    )


# ---------------------------------------------------------------------------
# execute() — return type
# ---------------------------------------------------------------------------

class TestAnalystAgentReturnType:
    """Tests that validate the output schema."""

    def test_returns_financial_analysis_instance(self) -> None:
        """execute() must return a FinancialAnalysis."""
        agent = _make_agent()
        result = agent.execute(_make_data())
        assert isinstance(result, FinancialAnalysis)

    def test_result_has_all_fields(self) -> None:
        """All FinancialAnalysis fields must be populated."""
        agent = _make_agent()
        result = agent.execute(_make_data())
        assert isinstance(result.liquidity, str)
        assert isinstance(result.profitability, str)
        assert isinstance(result.debt_level, str)
        assert isinstance(result.strengths, list)
        assert isinstance(result.risks, list)

    def test_strengths_list_is_non_empty(self) -> None:
        """strengths must always have at least one entry."""
        agent = _make_agent()
        result = agent.execute(_make_data())
        assert len(result.strengths) >= 1

    def test_risks_list_is_non_empty(self) -> None:
        """risks must always have at least one entry."""
        agent = _make_agent()
        result = agent.execute(_make_data())
        assert len(result.risks) >= 1


# ---------------------------------------------------------------------------
# Debt level logic
# ---------------------------------------------------------------------------

class TestAnalystAgentDebtLevel:
    """Tests for debt-level assessment."""

    def test_low_debt_ratio_is_saudavel(self) -> None:
        """debt < 40 % equity → 'Saudável'."""
        agent = _make_agent()
        # debt=80, equity=300 → ratio=0.27 → Saudável
        result = agent.execute(_make_data(debt="R$ 80 bilhões", equity="R$ 300 bilhões"))
        assert result.debt_level == "Saudável"

    def test_moderate_debt_ratio_is_moderado(self) -> None:
        """40 % ≤ debt < 80 % equity → 'Moderado'."""
        agent = _make_agent()
        # debt=150, equity=300 → ratio=0.50 → Moderado
        result = agent.execute(_make_data(debt="R$ 150 bilhões", equity="R$ 300 bilhões"))
        assert result.debt_level == "Moderado"

    def test_high_debt_ratio_is_elevado(self) -> None:
        """debt ≥ 80 % equity → 'Elevado'."""
        agent = _make_agent()
        # debt=280, equity=300 → ratio=0.93 → Elevado
        result = agent.execute(_make_data(debt="R$ 280 bilhões", equity="R$ 300 bilhões"))
        assert result.debt_level == "Elevado"


# ---------------------------------------------------------------------------
# Liquidity logic
# ---------------------------------------------------------------------------

class TestAnalystAgentLiquidity:
    """Tests for liquidity assessment."""

    def test_high_profit_revenue_ratio_is_alta(self) -> None:
        """profit/revenue ≥ 25 % → 'Alta'."""
        agent = _make_agent()
        # profit=130, revenue=500 → ratio=0.26 → Alta
        result = agent.execute(_make_data(profit="R$ 130 bilhões", revenue="R$ 500 bilhões"))
        assert result.liquidity == "Alta"

    def test_low_profit_revenue_ratio_is_baixa(self) -> None:
        """profit/revenue < 10 % → 'Baixa'."""
        agent = _make_agent()
        # profit=20, revenue=500 → ratio=0.04 → Baixa
        result = agent.execute(_make_data(profit="R$ 20 bilhões", revenue="R$ 500 bilhões"))
        assert result.liquidity == "Baixa"


# ---------------------------------------------------------------------------
# Profitability logic
# ---------------------------------------------------------------------------

class TestAnalystAgentProfitability:
    """Tests for profitability (net margin) assessment."""

    def test_margin_above_20_percent_is_alta(self) -> None:
        """Net margin ≥ 20 % → 'Alta'."""
        agent = _make_agent()
        # profit=120, revenue=500 → margin=0.24 → Alta
        result = agent.execute(_make_data(profit="R$ 120 bilhões", revenue="R$ 500 bilhões"))
        assert result.profitability == "Alta"

    def test_margin_between_8_and_20_is_moderada(self) -> None:
        """8 % ≤ net margin < 20 % → 'Moderada'."""
        agent = _make_agent()
        # profit=50, revenue=500 → margin=0.10 → Moderada
        result = agent.execute(_make_data(profit="R$ 50 bilhões", revenue="R$ 500 bilhões"))
        assert result.profitability == "Moderada"

    def test_margin_below_8_percent_is_baixa(self) -> None:
        """Net margin < 8 % → 'Baixa'."""
        agent = _make_agent()
        # profit=30, revenue=500 → margin=0.06 → Baixa
        result = agent.execute(_make_data(profit="R$ 30 bilhões", revenue="R$ 500 bilhões"))
        assert result.profitability == "Baixa"


# ---------------------------------------------------------------------------
# Edge cases — None / missing data
# ---------------------------------------------------------------------------

class TestAnalystAgentNullData:
    """Tests for missing or None financial fields."""

    def test_all_none_fields_does_not_crash(self) -> None:
        """None values must produce a valid FinancialAnalysis without raising."""
        agent = _make_agent()
        data = FinancialData(company="Unknown", revenue=None, profit=None, debt=None, equity=None)
        result = agent.execute(data)
        assert isinstance(result, FinancialAnalysis)

    def test_zero_revenue_returns_insufficient_data_for_liquidity(self) -> None:
        """Zero revenue must return 'Dados insuficientes' for liquidity."""
        agent = _make_agent()
        data = FinancialData(company="Empty", revenue="0", profit="0", debt="0", equity="0")
        result = agent.execute(data)
        assert result.liquidity == "Dados insuficientes"

    def test_unavailable_data_string_treated_as_zero(self) -> None:
        """'Dados não disponíveis' must parse to 0.0 gracefully."""
        from agents.analyst_agent import _parse_currency
        assert _parse_currency("Dados não disponíveis") == 0.0

    def test_parse_currency_handles_none(self) -> None:
        """_parse_currency(None) must return 0.0."""
        from agents.analyst_agent import _parse_currency
        assert _parse_currency(None) == 0.0

    def test_parse_currency_standard_value(self) -> None:
        """_parse_currency must correctly parse 'R$ 502,3 bilhões'."""
        from agents.analyst_agent import _parse_currency
        assert _parse_currency("R$ 502,3 bilhões") == pytest.approx(502.3)
