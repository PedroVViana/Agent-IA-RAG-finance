"""Document ingestion and semantic search API routes.

Sprint 5 — Analysis API Layer.
"""

from fastapi import APIRouter, HTTPException, Query

from app.config import settings
from domain.exceptions import ConfigurationException, InfrastructureException
from domain.schemas import IngestionResponse, SearchResponse
from infrastructure.logger import get_logger

logger = get_logger(__name__, level=settings.LOG_LEVEL)

router = APIRouter(
    prefix="/documents",
    tags=["Documents"],
)


@router.post(
    "/ingest",
    response_model=IngestionResponse,
    summary="Ingest PDF Documents",
    status_code=200,
)
async def ingest_documents() -> IngestionResponse:
    """Discover, chunk, embed, and index all PDFs in the raw reports directory.

    Raises:
        422: If ``GEMINI_API_KEY`` is not configured.
        500: If a filesystem or ChromaDB error occurs.
    """
    from rag.ingestor import ingest_documents as _ingest

    logger.info("POST /documents/ingest called.")
    try:
        stats = _ingest(settings.RAW_REPORTS_DIR)
    except ConfigurationException as exc:
        logger.error("Configuration error during ingestion: %s", exc.message)
        raise HTTPException(status_code=422, detail=exc.message) from exc
    except InfrastructureException as exc:
        logger.error("Infrastructure error during ingestion: %s", exc.message)
        raise HTTPException(status_code=500, detail=exc.message) from exc

    return IngestionResponse(**stats)


@router.get(
    "/search",
    response_model=SearchResponse,
    summary="Semantic Document Search",
)
async def search_documents(
    query: str = Query(..., description="Natural-language search query.", min_length=1),
    k: int = Query(4, description="Maximum number of results to return.", ge=1, le=20),
) -> SearchResponse:
    """Retrieve the most semantically relevant document chunks for *query*.

    Raises:
        422: If ``GEMINI_API_KEY`` is not configured.
        500: If the vector store has not been initialised.
    """
    from rag.retriever import search_documents as _search

    logger.info("GET /documents/search query=%r k=%d", query, k)
    try:
        docs = _search(query=query, k=k)
    except ConfigurationException as exc:
        logger.error("Configuration error during search: %s", exc.message)
        raise HTTPException(status_code=422, detail=exc.message) from exc
    except InfrastructureException as exc:
        logger.error("Infrastructure error during search: %s", exc.message)
        raise HTTPException(status_code=500, detail=exc.message) from exc

    return SearchResponse(
        query=query,
        results=[doc.page_content for doc in docs],
    )
