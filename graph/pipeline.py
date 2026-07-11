"""LangGraph pipeline factory for the FinanceAI multi-agent system.

Sprint 4 — LangGraph Orchestration.

Builds a compiled :class:`~langgraph.graph.StateGraph` that wires the three
specialized agents (researcher → analyst → report) through shared state,
replacing the manual sequential orchestration from Sprint 3.

Why LangGraph?
    * **Shared state** — every node reads from and writes to the same dict,
      eliminating explicit argument passing between agents.
    * **Traceability** — LangGraph's runtime records the full state at each
      step, enabling debugging and future observability integration.
    * **Future extensibility** — conditional routing, parallel branches, and
      human-in-the-loop checkpoints can be added without touching node code.
    * **Standardised error handling** — errors accumulate in ``state["errors"]``
      without interrupting the graph, enabling graceful degradation.

Graph topology::

    START → research_node → analysis_node → report_node → END

Example::

    from graph.pipeline import create_financial_pipeline
    from agents.researcher_agent import ResearcherAgent
    from agents.analyst_agent import AnalystAgent
    from agents.report_agent import ReportAgent

    pipeline = create_financial_pipeline(
        researcher_agent=ResearcherAgent(use_rag=False),
        analyst_agent=AnalystAgent(),
        report_agent=ReportAgent(),
    )

    result = pipeline.invoke({"company": "Petrobras", "errors": []})
    print(result["report"]["summary"])
"""

from __future__ import annotations

from langgraph.graph import END, StateGraph

from graph.state import FinancialGraphState
from infrastructure.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Error helper
# ---------------------------------------------------------------------------


def append_error(state: FinancialGraphState, message: str) -> FinancialGraphState:
    """Append a non-fatal error message to the state without stopping the graph.

    Preserves all previous errors; returns a new state dict (immutable update
    pattern expected by LangGraph nodes).

    Args:
        state: Current graph state.
        message: Human-readable error description to append.

    Returns:
        Updated state dict with the new error appended to ``state["errors"]``.

    Example::

        state = append_error(state, "Research failed: API key missing")
        # state["errors"] == ["Research failed: API key missing"]
    """
    errors: list[str] = list(state.get("errors") or [])
    errors.append(message)
    return {**state, "errors": errors}


# ---------------------------------------------------------------------------
# Pipeline factory
# ---------------------------------------------------------------------------


def create_financial_pipeline(
    researcher_agent,
    analyst_agent,
    report_agent,
):
    """Build and compile the FinanceAI LangGraph pipeline.

    Creates a :class:`~langgraph.graph.StateGraph` with three registered
    nodes connected in a linear chain:

        research → analysis → report → END

    Each node receives the full :class:`~graph.state.FinancialGraphState`
    dict and returns an updated copy containing the node's output key.
    Errors are accumulated in ``state["errors"]`` and never interrupt
    execution.

    Args:
        researcher_agent: Instance of
            :class:`~agents.researcher_agent.ResearcherAgent` (or any mock
            with a compatible ``execute(company: str)`` method).
        analyst_agent: Instance of
            :class:`~agents.analyst_agent.AnalystAgent` (or compatible mock).
        report_agent: Instance of
            :class:`~agents.report_agent.ReportAgent` (or compatible mock).

    Returns:
        A compiled LangGraph
        :class:`~langgraph.graph.CompiledStateGraph` ready to be invoked
        via ``pipeline.invoke(initial_state)``.
    """

    # ------------------------------------------------------------------
    # Node definitions (closures capture agent references)
    # ------------------------------------------------------------------

    def research_node(state: FinancialGraphState) -> FinancialGraphState:
        """Execute the ResearcherAgent and populate ``financial_data``.

        Args:
            state: Current graph state. Must contain ``company``.

        Returns:
            State updated with ``financial_data`` dict, or an error entry
            if the agent raised an exception.
        """
        company: str = state["company"]
        logger.info("LangGraph [research_node]: company=%r", company)

        try:
            financial_data = researcher_agent.execute(company)
            serialised = {
                "company": financial_data.company,
                "revenue": financial_data.revenue,
                "profit": financial_data.profit,
                "debt": financial_data.debt,
                "equity": financial_data.equity,
            }
            logger.info(
                "LangGraph [research_node]: done — revenue=%r", serialised.get("revenue")
            )
            return {**state, "financial_data": serialised}

        except Exception as exc:  # noqa: BLE001
            msg = f"research_node failed: {exc}"
            logger.error("LangGraph [research_node]: %s", msg)
            return append_error(state, msg)

    def analysis_node(state: FinancialGraphState) -> FinancialGraphState:
        """Execute the AnalystAgent and populate ``analysis``.

        Reads ``financial_data`` from state; skips analysis and records an
        error if the field is missing (e.g. research node failed).

        Args:
            state: Current graph state. Expected to contain ``financial_data``.

        Returns:
            State updated with ``analysis`` dict, or an error entry if the
            agent raised an exception or if ``financial_data`` is absent.
        """
        logger.info("LangGraph [analysis_node]: company=%r", state.get("company"))

        raw = state.get("financial_data")
        if not raw:
            msg = "analysis_node skipped: financial_data not available in state."
            logger.warning("LangGraph [analysis_node]: %s", msg)
            return append_error(state, msg)

        try:
            from domain.schemas import FinancialData

            financial_data = FinancialData(**raw)
            financial_analysis = analyst_agent.execute(financial_data)

            serialised = {
                "liquidity": financial_analysis.liquidity,
                "profitability": financial_analysis.profitability,
                "debt_level": financial_analysis.debt_level,
                "strengths": financial_analysis.strengths,
                "risks": financial_analysis.risks,
            }
            logger.info(
                "LangGraph [analysis_node]: done — liquidity=%r profitability=%r",
                serialised["liquidity"],
                serialised["profitability"],
            )
            return {**state, "analysis": serialised}

        except Exception as exc:  # noqa: BLE001
            msg = f"analysis_node failed: {exc}"
            logger.error("LangGraph [analysis_node]: %s", msg)
            return append_error(state, msg)

    def report_node(state: FinancialGraphState) -> FinancialGraphState:
        """Execute the ReportAgent and populate ``report``.

        Reads ``company`` and ``analysis`` from state; skips report generation
        and records an error if ``analysis`` is missing.

        Args:
            state: Current graph state. Expected to contain ``analysis``.

        Returns:
            State updated with ``report`` dict, or an error entry if the
            agent raised an exception or if ``analysis`` is absent.
        """
        company: str = state["company"]
        logger.info("LangGraph [report_node]: company=%r", company)

        raw_analysis = state.get("analysis")
        if not raw_analysis:
            msg = "report_node skipped: analysis not available in state."
            logger.warning("LangGraph [report_node]: %s", msg)
            return append_error(state, msg)

        try:
            from domain.schemas import FinancialAnalysis

            financial_analysis = FinancialAnalysis(**raw_analysis)
            executive_report = report_agent.execute((company, financial_analysis))

            serialised = {
                "company": executive_report.company,
                "summary": executive_report.summary,
                "analysis": executive_report.analysis.model_dump(),
                "recommendations": executive_report.recommendations,
            }
            logger.info(
                "LangGraph [report_node]: done — %d recommendation(s).",
                len(serialised["recommendations"]),
            )
            return {**state, "report": serialised}

        except Exception as exc:  # noqa: BLE001
            msg = f"report_node failed: {exc}"
            logger.error("LangGraph [report_node]: %s", msg)
            return append_error(state, msg)

    # ------------------------------------------------------------------
    # Graph assembly
    # ------------------------------------------------------------------

    graph = StateGraph(FinancialGraphState)

    graph.add_node("research", research_node)
    graph.add_node("analysis", analysis_node)
    graph.add_node("report", report_node)

    graph.set_entry_point("research")
    graph.add_edge("research", "analysis")
    graph.add_edge("analysis", "report")
    graph.add_edge("report", END)

    logger.info("LangGraph pipeline compiled: research → analysis → report → END")
    return graph.compile()
