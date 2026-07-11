"""Shared state schema for the FinanceAI LangGraph pipeline.

Sprint 4 — LangGraph Orchestration.

LangGraph passes a single mutable state dictionary between nodes.
``FinancialGraphState`` is a :class:`typing.TypedDict` that defines the
complete structure of that shared state, ensuring type-safety across the
entire graph without introducing hidden coupling between nodes.

Design rules:
    * All node outputs are **merged** into the existing state dict, not
      created from scratch.  Each node only mutates the keys it owns.
    * ``NotRequired`` fields start absent and are populated as the graph
      progresses, reflecting the incremental nature of the pipeline.
    * The ``errors`` list accumulates non-fatal problems encountered by any
      node; the graph continues to END even when errors are present.

State lifecycle::

    START
      company="Petrobras", errors=[]
        ↓ research_node
      + financial_data={...}
        ↓ analysis_node
      + analysis={...}
        ↓ report_node
      + report={...}
    END

Example::

    from graph.state import FinancialGraphState

    initial: FinancialGraphState = {
        "company": "Petrobras",
        "errors": [],
    }
"""

from typing import NotRequired, TypedDict


class FinancialGraphState(TypedDict):
    """Shared mutable state passed between all nodes in the financial pipeline.

    Attributes:
        company: Company name being analysed. Set at graph entry; never mutated.
        financial_data: Raw financial figures produced by the research node.
            Keys: ``company``, ``revenue``, ``profit``, ``debt``, ``equity``.
        analysis: Qualitative financial analysis produced by the analysis node.
            Keys: ``liquidity``, ``profitability``, ``debt_level``,
            ``strengths``, ``risks``.
        report: Full executive report produced by the report node.
            Keys: ``company``, ``summary``, ``analysis``, ``recommendations``.
        errors: Accumulates non-fatal error messages from any node.
            The graph continues to END regardless of this list's content.
    """

    company: str
    financial_data: NotRequired[dict]
    analysis: NotRequired[dict]
    report: NotRequired[dict]
    errors: NotRequired[list[str]]
