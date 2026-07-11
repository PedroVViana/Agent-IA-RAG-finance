"""Tests for AuditLogger (infrastructure/audit_logger.py).

Sprint 6 — Governance, Observability & Audit Trail.
"""

import json
from pathlib import Path
from infrastructure.audit_logger import AuditLogger


def test_audit_logger_creates_json_file(tmp_path: Path) -> None:
    """AuditLogger must serialize and save a valid JSON file in the target directory."""
    logger = AuditLogger(base_dir=tmp_path)
    
    analysis_id = "test-uuid-1234"
    company = "Petrobras"
    status = "completed"
    processing_time = 1.45
    errors = []
    steps = ["research", "analysis", "report"]
    report_gen = True

    saved_path_str = logger.save_analysis_audit(
        analysis_id=analysis_id,
        company=company,
        status=status,
        processing_time_seconds=processing_time,
        errors=errors,
        pipeline_steps=steps,
        report_generated=report_gen,
    )

    saved_path = Path(saved_path_str)
    assert saved_path.exists()
    assert saved_path.name == f"analysis_{analysis_id}.json"

    # Verify JSON structure
    with open(saved_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["analysis_id"] == analysis_id
    assert data["company"] == company
    assert data["status"] == status
    assert data["processing_time_seconds"] == processing_time
    assert data["errors_count"] == 0
    assert data["errors"] == errors
    assert data["pipeline_steps"] == steps
    assert data["report_generated"] == report_gen
    assert "created_at" in data


def test_audit_logger_calculates_errors_count_correctly(tmp_path: Path) -> None:
    """AuditLogger must correctly calculate and store the error count."""
    logger = AuditLogger(base_dir=tmp_path)

    analysis_id = "test-uuid-errors"
    errors = ["research failed", "analysis skipped"]

    saved_path_str = logger.save_analysis_audit(
        analysis_id=analysis_id,
        company="Vale",
        status="completed_with_errors",
        processing_time_seconds=0.88,
        errors=errors,
        pipeline_steps=["research"],
        report_generated=False,
    )

    saved_path = Path(saved_path_str)
    with open(saved_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["errors_count"] == 2
    assert data["errors"] == errors
