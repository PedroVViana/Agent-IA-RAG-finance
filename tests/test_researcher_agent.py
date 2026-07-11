"""Tests for ResearcherAgent (agents/researcher_agent.py).

All external dependencies (RAG, ChromaDB) are mocked so tests are fast
and require no API key or ingested documents.
"""

import pytest
from unittest.mock import MagicMock, patch

from domain.schemas import FinancialData


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_agent(use_rag: bool = False):
    from agents.researcher_agent import ResearcherAgent
    return ResearcherAgent(use_rag=use_rag)


# ---------------------------------------------------------------------------
# execute() — known companies
# ---------------------------------------------------------------------------

class TestResearcherAgentKnownCompany:
    """Tests for companies present in the mock database."""

    def test_returns_financial_data_instance(self) -> None:
        """execute() must always return a FinancialData object."""
        agent = _make_agent()
        result = agent.execute("Petrobras")
        assert isinstance(result, FinancialData)

    def test_company_name_preserved(self) -> None:
        """FinancialData.company must match the input company name."""
        agent = _make_agent()
        result = agent.execute("Petrobras")
        assert result.company == "Petrobras"

    def test_known_company_has_all_fields(self) -> None:
        """All financial fields must be non-None for a known company."""
        agent = _make_agent()
        result = agent.execute("Petrobras")
        assert result.revenue is not None
        assert result.profit is not None
        assert result.debt is not None
        assert result.equity is not None

    def test_case_insensitive_lookup(self) -> None:
        """Mock database lookup must be case-insensitive."""
        agent = _make_agent()
        result_lower = agent.execute("petrobras")
        result_upper = agent.execute("PETROBRAS")
        assert result_lower.revenue == result_upper.revenue

    def test_vale_returns_data(self) -> None:
        """Vale must be found in the mock database."""
        agent = _make_agent()
        result = agent.execute("Vale")
        assert result.revenue is not None
        assert "bilhões" in (result.revenue or "")


# ---------------------------------------------------------------------------
# execute() — unknown company
# ---------------------------------------------------------------------------

class TestResearcherAgentUnknownCompany:
    """Tests for companies NOT present in the mock database."""

    def test_unknown_company_returns_financial_data(self) -> None:
        """execute() must return a FinancialData even for unknown companies."""
        agent = _make_agent()
        result = agent.execute("EmpresaDesconhecidaXYZ")
        assert isinstance(result, FinancialData)

    def test_unknown_company_fields_contain_fallback_text(self) -> None:
        """Unknown companies must return a fallback message, not None."""
        agent = _make_agent()
        result = agent.execute("EmpresaDesconhecidaXYZ")
        assert result.revenue is not None
        assert "não disponíveis" in (result.revenue or "").lower()

    def test_empty_string_company_returns_data(self) -> None:
        """An empty company name should not crash — returns default mock."""
        agent = _make_agent()
        result = agent.execute("  ")
        assert isinstance(result, FinancialData)


# ---------------------------------------------------------------------------
# execute() — RAG fallback behaviour
# ---------------------------------------------------------------------------

class TestResearcherAgentRagFallback:
    """Tests for graceful RAG degradation."""

    @patch("agents.researcher_agent.ResearcherAgent._enrich_from_rag")
    def test_rag_failure_does_not_propagate(self, mock_enrich: MagicMock) -> None:
        """A RAG failure must be swallowed; mock data must still be returned."""
        from domain.exceptions import ConfigurationException
        mock_enrich.side_effect = ConfigurationException("No key")
        agent = _make_agent(use_rag=True)
        # Should not raise
        result = agent.execute("Petrobras")
        assert isinstance(result, FinancialData)

    @patch("agents.researcher_agent.ResearcherAgent._enrich_from_rag")
    def test_use_rag_false_skips_enrich(self, mock_enrich: MagicMock) -> None:
        """When use_rag=False the _enrich_from_rag method must never be called."""
        agent = _make_agent(use_rag=False)
        agent.execute("Petrobras")
        mock_enrich.assert_not_called()

    @patch("rag.retriever.load_vectorstore")
    def test_rag_enabled_attempts_retrieval(self, mock_vs: MagicMock) -> None:
        """With use_rag=True, the agent should attempt vector-store retrieval."""
        from domain.exceptions import ConfigurationException
        mock_vs.side_effect = ConfigurationException("No key")
        agent = _make_agent(use_rag=True)
        result = agent.execute("Petrobras")
        # Still returns mock data despite RAG failure
        assert isinstance(result, FinancialData)
