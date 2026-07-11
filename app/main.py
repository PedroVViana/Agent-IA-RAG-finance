"""FinanceAI FastAPI Application Entry-Point.

Instantiates the FastAPI application, registers routers and lifecycle hooks,
and exposes the ASGI-compatible ``app`` object consumed by the ASGI server.
"""

from contextlib import asynccontextmanager
from collections.abc import AsyncGenerator

from fastapi import FastAPI

from app.config import settings
from app.routers import health, documents, analyses
from infrastructure.logger import get_logger

logger = get_logger(__name__, level=settings.LOG_LEVEL)


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncGenerator[None, None]:
    """Manage application startup and shutdown lifecycle."""
    logger.info(
        "Starting %s v%s [%s]",
        settings.PROJECT_NAME,
        settings.VERSION,
        settings.ENVIRONMENT,
    )
    yield
    logger.info("Shutting down %s.", settings.PROJECT_NAME)


def create_app() -> FastAPI:
    """FastAPI application factory."""
    application = FastAPI(
        title=settings.PROJECT_NAME,
        version=settings.VERSION,
        description="Multi-Agent Financial Analysis Platform with RAG and LangGraph",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    # Register routers
    application.include_router(health.router)
    application.include_router(documents.router)
    application.include_router(analyses.router)
    application.include_router(analyses.legacy_router)

    return application


app = create_app()
