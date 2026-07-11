"""Health and general status API routes.

Sprint 5 — Analysis API Layer.
"""

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.config import settings
from domain.schemas import HealthResponse
from infrastructure.logger import get_logger

logger = get_logger(__name__, level=settings.LOG_LEVEL)

router = APIRouter(tags=["Health"])


@router.get("/", summary="Root")
async def root() -> JSONResponse:
    """Return a simple welcome message."""
    logger.debug("Root endpoint called.")
    return JSONResponse(content={"message": "FinanceAI API"})


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health Check",
)
async def health() -> HealthResponse:
    """Return the current health status of the service."""
    logger.debug("Health endpoint called.")
    return HealthResponse(
        status="healthy",
        service=settings.PROJECT_NAME,
        version=settings.VERSION,
        environment=settings.ENVIRONMENT,
    )
