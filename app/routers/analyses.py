"""Financial analysis API routes.

Sprint 6 — Governance, Observability & Audit Trail.
"""

import time
import uuid
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse

from app.config import settings
from app.dependencies import get_analysis_service, get_audit_logger
from domain.schemas import AnalysisAPIResponse, AnalysisRequest
from infrastructure.audit_logger import AuditLogger
from infrastructure.logger import get_logger
from infrastructure.monitoring import (
    calculate_status,
    extract_pipeline_steps,
    has_report,
)
from services.analysis_service import AnalysisService

logger = get_logger(__name__, level=settings.LOG_LEVEL)

router = APIRouter(
    prefix="/analyses",
    tags=["Analyses"],
)

legacy_router = APIRouter(
    prefix="/analysis",
    tags=["Legacy"],
)


@router.post(
    "",
    response_model=AnalysisAPIResponse,
    summary="Create Financial Analysis (LangGraph)",
    status_code=200,
)
async def create_analysis(
    request: AnalysisRequest,
    service: AnalysisService = Depends(get_analysis_service),
    audit_logger: AuditLogger = Depends(get_audit_logger),
) -> AnalysisAPIResponse:
    """Run the multi-agent financial analysis pipeline for a company.

    Orchestrates ResearcherAgent → AnalystAgent → ReportAgent via a compiled
    LangGraph StateGraph. Returns the full API response with transaction UUID,
    processing metrics, execution status, and audit path.

    Raises:
        500: If an unexpected error occurs during execution.
    """
    analysis_id = uuid.uuid4()
    company = request.company
    logger.info("POST /analyses initiated. analysis_id=%s, company=%r", analysis_id, company)

    start_time = time.perf_counter()
    try:
        state = service.analyze_company(company)
    except Exception as exc:
        logger.error(
            f"Analysis failed | id={analysis_id} | company={company} | error={exc}"
        )
        raise HTTPException(
            status_code=500,
            detail="Unexpected error while processing financial analysis.",
        ) from exc

    duration = time.perf_counter() - start_time
    errors = state.get("errors") or []
    status = calculate_status(errors)
    steps = extract_pipeline_steps(state)
    report_gen = has_report(state)

    audit_file = None
    try:
        audit_file = audit_logger.save_analysis_audit(
            analysis_id=str(analysis_id),
            company=company,
            status=status,
            processing_time_seconds=duration,
            errors=errors,
            pipeline_steps=steps,
            report_generated=report_gen,
        )
    except Exception as audit_exc:
        logger.error(
            "Audit logger failed to save audit log for analysis_id=%s: %s",
            analysis_id,
            audit_exc,
            exc_info=True,
        )

    logger.info(
        f"Analysis completed | id={analysis_id} | company={company} | status={status} | time={duration}s | errors={len(errors)}"
    )

    return AnalysisAPIResponse(
        analysis_id=analysis_id,
        company=company,
        status=status,
        financial_data=state.get("financial_data"),
        analysis=state.get("analysis"),
        report=state.get("report"),
        errors=errors,
        processing_time_seconds=duration,
        audit_file=audit_file,
    )


@legacy_router.post(
    "/mock",
    summary="Legacy Multi-Agent Financial Analysis (LangGraph)",
    status_code=200,
    deprecated=True,
)
async def mock_analysis(
    request: AnalysisRequest,
    service: AnalysisService = Depends(get_analysis_service),
) -> JSONResponse:
    """Run the full LangGraph pipeline (Legacy /analysis/mock route).

    Deprecated in favor of POST /analyses. Kept for backward compatibility.
    """
    logger.info("POST /analysis/mock (Legacy) called for company=%r.", request.company)
    try:
        state = service.analyze_company(request.company)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("Unexpected error in legacy analysis pipeline: %s", exc)
        raise HTTPException(
            status_code=500, detail="Erro interno no pipeline de analise."
        ) from exc

    logger.info("POST /analysis/mock (Legacy) completed for company=%r.", request.company)
    return JSONResponse(content=state)
