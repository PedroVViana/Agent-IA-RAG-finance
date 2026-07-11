"""Analysis Service — Sprint 4: LangGraph Orchestration.

Replaces the manual sequential orchestration from Sprint 3 with a compiled
LangGraph :class:`~langgraph.graph.StateGraph`, gaining shared state,
traceability, and future extensibility (conditional routing, parallel branches,
human-in-the-loop checkpoints) at zero extra cost to agent code.

Orchestration flow (via LangGraph)::

    START
      ↓ research_node   (ResearcherAgent)
      ↓ analysis_node   (AnalystAgent)
      ↓ report_node     (ReportAgent)
    END

Design decisions:
    * Agents are injected via constructor — the service is fully testable with
      mocks that implement a compatible ``execute()`` signature.
    * ``analyze_company`` returns the **full graph state** dict so callers can
      inspect intermediate results (``financial_data``, ``analysis``) and the
      ``errors`` list without additional round-trips.
    * Input validation (empty company name) is performed before invoking the
      graph to provide a clear ValueError rather than an obscure state error.
    * The Sprint 3 method signature is preserved so existing tests continue
      to call ``analyze_company(company)`` unchanged.

Example::

    from services.analysis_service import AnalysisService
    from agents.researcher_agent import ResearcherAgent
    from agents.analyst_agent import AnalystAgent
    from agents.report_agent import ReportAgent

    service = AnalysisService(
        researcher=ResearcherAgent(use_rag=False),
        analyst=AnalystAgent(),
        reporter=ReportAgent(),
    )
    result = service.analyze_company("Petrobras")
    # result is a dict: {company, financial_data, analysis, report, errors}
    print(result["report"]["summary"])
"""

from graph.pipeline import create_financial_pipeline
from infrastructure.logger import get_logger
from agents.researcher_agent import ResearcherAgent
from agents.analyst_agent import AnalystAgent
from agents.report_agent import ReportAgent

logger = get_logger(__name__)


class AnalysisService:
    """Orchestrates the financial analysis pipeline via LangGraph.

    Compiles a :class:`~langgraph.graph.StateGraph` from three specialised
    agents on construction and delegates all orchestration logic to it.

    Attributes:
        pipeline: Compiled LangGraph pipeline (research → analysis → report).
    """

    def __init__(
        self,
        researcher: ResearcherAgent,
        analyst: AnalystAgent,
        reporter: ReportAgent,
    ) -> None:
        """Initialise the service and compile the LangGraph pipeline.

        Args:
            researcher: :class:`~agents.researcher_agent.ResearcherAgent` instance.
            analyst: :class:`~agents.analyst_agent.AnalystAgent` instance.
            reporter: :class:`~agents.report_agent.ReportAgent` instance.
        """
        self.pipeline = create_financial_pipeline(
            researcher_agent=researcher,
            analyst_agent=analyst,
            report_agent=reporter,
        )
        logger.info("AnalysisService initialised with LangGraph pipeline.")

    def analyze_company(self, company: str) -> dict:
        """Run the LangGraph pipeline for the given company.

        Invokes the compiled graph with an initial state containing only the
        company name and an empty errors list.  LangGraph propagates the state
        through research → analysis → report nodes and returns the final
        accumulated state.

        Args:
            company: Company name to analyse (e.g. ``"Petrobras"``).
                Leading/trailing whitespace is stripped.

        Returns:
            Final graph state dict with keys:
                * ``company`` (str)
                * ``financial_data`` (dict | absent on research failure)
                * ``analysis`` (dict | absent on analysis failure)
                * ``report`` (dict | absent on report failure)
                * ``errors`` (list[str] — empty on full success)

        Raises:
            ValueError: If *company* is an empty string after stripping.
        """
        company = company.strip()
        if not company:
            raise ValueError("Company name must not be empty.")

        logger.info("AnalysisService: invoking LangGraph pipeline for company=%r.", company)

        initial_state = {
            "company": company,
            "errors": [],
        }

        result: dict = self.pipeline.invoke(initial_state)

        error_count = len(result.get("errors") or [])
        if error_count:
            logger.warning(
                "AnalysisService: pipeline completed with %d error(s) for company=%r.",
                error_count,
                company,
            )
        else:
            logger.info(
                "AnalysisService: pipeline completed successfully for company=%r.", company
            )

        return result
