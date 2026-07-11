"""Monitoring helpers for analysis pipeline telemetry.

Sprint 6 — Governance, Observability & Audit Trail.
"""


def calculate_status(errors: list[str]) -> str:
    """Calculate pipeline status based on whether errors list is empty.

    Args:
        errors: List of accumulated error strings.

    Returns:
        "completed" if no errors exist, otherwise "completed_with_errors".
    """
    return "completed_with_errors" if errors else "completed"


def extract_pipeline_steps(result: dict) -> list[str]:
    """Extract executed nodes from the graph result dict.

    Args:
        result: Final graph state dictionary.

    Returns:
        A list of step names executed (defaults to ["research", "analysis", "report"]).
    """
    # For now, return a static list of the expected sequential steps.
    return ["research", "analysis", "report"]


def has_report(result: dict) -> bool:
    """Determine whether the report was successfully generated in the graph state.

    Args:
        result: Final graph state dictionary.

    Returns:
        True if the "report" key exists and contains data, else False.
    """
    return "report" in result and result["report"] is not None
