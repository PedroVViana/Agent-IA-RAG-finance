"""Tests for monitoring helpers (infrastructure/monitoring.py).

Sprint 6 — Governance, Observability & Audit Trail.
"""

from infrastructure.monitoring import (
    calculate_status,
    extract_pipeline_steps,
    has_report,
)


def test_calculate_status_no_errors() -> None:
    """calculate_status must return 'completed' if errors list is empty."""
    assert calculate_status([]) == "completed"


def test_calculate_status_with_errors() -> None:
    """calculate_status must return 'completed_with_errors' if errors list has elements."""
    assert calculate_status(["error 1"]) == "completed_with_errors"
    assert calculate_status(["error 1", "error 2"]) == "completed_with_errors"


def test_extract_pipeline_steps() -> None:
    """extract_pipeline_steps must return the list of executed steps."""
    result = {"company": "Petrobras"}
    steps = extract_pipeline_steps(result)
    assert steps == ["research", "analysis", "report"]


def test_has_report_true() -> None:
    """has_report must return True if the report field exists and is populated."""
    result_with_report = {"company": "Petrobras", "report": {"summary": "Exemplo"}}
    assert has_report(result_with_report) is True


def test_has_report_false() -> None:
    """has_report must return False if report is missing or None."""
    assert has_report({"company": "Petrobras"}) is False
    assert has_report({"company": "Petrobras", "report": None}) is False
