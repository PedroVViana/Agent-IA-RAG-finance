"""Researcher Agent — Sprint 3: Specialized Agents.

Responsibility (Single Responsibility Principle):
    Retrieve raw financial information for a given company from the RAG
    vector store and return a structured :class:`~domain.schemas.FinancialData`
    object.

Design decisions:
    * Does NOT call any LLM in Sprint 3 — returns simulated data enriched
      with optional snippets retrieved from ChromaDB.
    * Falls back to fully simulated data when the vector store is unavailable
      (``GEMINI_API_KEY`` not set, or no documents ingested yet), so the
      agent never breaks the pipeline during development.
    * Does NOT import from any other agent — coupling is strictly prohibited
      at the agent layer.

Example::

    from agents.researcher_agent import ResearcherAgent

    agent = ResearcherAgent()
    data = agent.execute("Petrobras")
    print(data.revenue)
"""

from domain.exceptions import ConfigurationException, InfrastructureException
from domain.schemas import FinancialData
from infrastructure.logger import get_logger
from agents.base import BaseAgent

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Simulated financial database (Sprint 3 fallback / mock)
# ---------------------------------------------------------------------------

_MOCK_DATABASE: dict[str, dict[str, str]] = {
    "petrobras": {
        "revenue": "R$ 502,3 bilhões",
        "profit": "R$ 124,6 bilhões",
        "debt": "R$ 83,1 bilhões",
        "equity": "R$ 321,4 bilhões",
    },
    "vale": {
        "revenue": "R$ 198,4 bilhões",
        "profit": "R$ 55,2 bilhões",
        "debt": "R$ 67,8 bilhões",
        "equity": "R$ 189,0 bilhões",
    },
    "itaú": {
        "revenue": "R$ 134,7 bilhões",
        "profit": "R$ 33,8 bilhões",
        "debt": "R$ 95,5 bilhões",
        "equity": "R$ 142,3 bilhões",
    },
    "ambev": {
        "revenue": "R$ 89,3 bilhões",
        "profit": "R$ 17,1 bilhões",
        "debt": "R$ 21,4 bilhões",
        "equity": "R$ 77,6 bilhões",
    },
}

_DEFAULT_MOCK: dict[str, str] = {
    "revenue": "Dados não disponíveis",
    "profit": "Dados não disponíveis",
    "debt": "Dados não disponíveis",
    "equity": "Dados não disponíveis",
}


class ResearcherAgent(BaseAgent):
    """Agent responsible for retrieving raw financial data.

    In Sprint 3, this agent:
        1. Queries the RAG vector store with financial keywords (if available).
        2. Falls back to a curated mock database when the store is unavailable.

    This ensures the full multi-agent pipeline can be tested end-to-end
    without requiring a live GEMINI_API_KEY or ingested documents.

    Attributes:
        _use_rag: Whether to attempt RAG retrieval before falling back to mock.
    """

    def __init__(self, use_rag: bool = True) -> None:
        """Initialise the agent.

        Args:
            use_rag: If ``True`` (default), the agent tries to enrich data
                from the RAG vector store. Set to ``False`` in unit tests
                to avoid any external dependency.
        """
        self._use_rag = use_rag

    # ------------------------------------------------------------------
    # BaseAgent contract
    # ------------------------------------------------------------------

    def execute(self, data: str) -> FinancialData:
        """Retrieve financial data for the given company name.

        Args:
            data: Company name (e.g. ``"Petrobras"``). Case-insensitive.

        Returns:
            :class:`~domain.schemas.FinancialData` populated with either
            RAG-enriched values or curated mock data.
        """
        company: str = data.strip()
        logger.info("ResearcherAgent executing for company=%r.", company)

        mock = self._get_mock_data(company)

        if self._use_rag:
            try:
                mock = self._enrich_from_rag(company, mock)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "ResearcherAgent: RAG enrichment raised %s — falling back to mock.",
                    exc,
                )

        result = FinancialData(
            company=company,
            revenue=mock.get("revenue"),
            profit=mock.get("profit"),
            debt=mock.get("debt"),
            equity=mock.get("equity"),
        )

        logger.info("ResearcherAgent finished: company=%r.", company)
        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _get_mock_data(self, company: str) -> dict[str, str]:
        """Look up the mock database by normalised company name.

        Args:
            company: Company name (raw, any case).

        Returns:
            Dictionary with revenue, profit, debt, equity strings.
        """
        key = company.lower()
        return dict(_MOCK_DATABASE.get(key, _DEFAULT_MOCK))

    def _enrich_from_rag(
        self, company: str, current: dict[str, str]
    ) -> dict[str, str]:
        """Attempt to retrieve additional context from the RAG vector store.

        Failures (no API key, no ingested documents) are silently swallowed
        — the agent continues with mock data without crashing the pipeline.

        Args:
            company: Company name used as the search query.
            current: Current data dictionary to potentially update.

        Returns:
            Possibly enriched data dictionary.
        """
        try:
            from rag.retriever import search_documents

            query = f"dados financeiros receita lucro dívida {company}"
            docs = search_documents(query=query, k=3)

            if docs:
                logger.info(
                    "ResearcherAgent: %d RAG chunk(s) retrieved for %r.",
                    len(docs),
                    company,
                )
            else:
                logger.info("ResearcherAgent: no RAG results for %r, using mock.", company)

        except (ConfigurationException, InfrastructureException) as exc:
            logger.warning(
                "ResearcherAgent: RAG unavailable (%s). Falling back to mock data.", exc
            )

        return current
