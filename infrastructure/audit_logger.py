"""Audit logging infrastructure for FinanceAI.

Sprint 6 — Governance, Observability & Audit Trail.
"""

import json
from datetime import datetime
from pathlib import Path


class AuditLogger:
    """Handles persistent serialization of analysis audit logs in JSON format.

    Enables traceability of execution times, status, steps, and any non-fatal
    errors occurred during graph execution.
    """

    def __init__(self, base_dir: Path | str | None = None) -> None:
        """Initialize the AuditLogger with an optional target directory.

        Args:
            base_dir: Custom directory where audit JSONs will be saved.
                Defaults to ``logs/audits/`` relative to the workspace root.
        """
        if base_dir is None:
            self.base_dir = Path(__file__).resolve().parent.parent / "logs" / "audits"
        else:
            self.base_dir = Path(base_dir)

    def save_analysis_audit(
        self,
        analysis_id: str,
        company: str,
        status: str,
        processing_time_seconds: float,
        errors: list[str],
        pipeline_steps: list[str],
        report_generated: bool,
    ) -> str:
        """Serialize and save analysis execution metadata as a JSON file.

        Args:
            analysis_id: Unique analysis transaction identifier.
            company: Name of the company analysed.
            status: Progress state ("completed" or "completed_with_errors").
            processing_time_seconds: Processing duration in seconds.
            errors: List of non-fatal errors during pipeline run.
            pipeline_steps: List of executed nodes.
            report_generated: True if the report node was executed successfully.

        Returns:
            The string path of the saved audit file.
        """
        # Ensure target directory exists
        self.base_dir.mkdir(parents=True, exist_ok=True)

        file_path = self.base_dir / f"analysis_{analysis_id}.json"

        audit_data = {
            "analysis_id": analysis_id,
            "company": company,
            "status": status,
            "processing_time_seconds": processing_time_seconds,
            "errors_count": len(errors),
            "errors": errors,
            "pipeline_steps": pipeline_steps,
            "report_generated": report_generated,
            "created_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        }

        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(audit_data, f, indent=2, ensure_ascii=False)

        return str(file_path.resolve())
