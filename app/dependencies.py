"""FastAPI dependency providers.

Centralises shared dependencies that are injected into route handlers,
keeping business logic decoupled from the framework layer.
"""

from app.config import Settings, settings
from agents.researcher_agent import ResearcherAgent
from agents.analyst_agent import AnalystAgent
from agents.report_agent import ReportAgent
from services.analysis_service import AnalysisService
from infrastructure.audit_logger import AuditLogger


def get_settings() -> Settings:
    """Return the application settings singleton.

    Returns:
        The global Settings instance.

    Example::

        @app.get("/example")
        def example(cfg: Settings = Depends(get_settings)):
            return {"env": cfg.ENVIRONMENT}
    """
    return settings


def get_analysis_service() -> AnalysisService:
    """Construct and return an :class:`~services.analysis_service.AnalysisService`.

    Instantiates each specialized agent and injects them into the service.
    The :class:`~agents.researcher_agent.ResearcherAgent` is configured with
    ``use_rag=True`` so it will attempt RAG enrichment when a
    ``GEMINI_API_KEY`` is available, silently falling back to mock data
    when it is not.

    Returns:
        A fully wired :class:`~services.analysis_service.AnalysisService`
        ready to orchestrate the analysis pipeline.

    Example::

        @app.post("/analysis/mock")
        async def mock_analysis(
            service: AnalysisService = Depends(get_analysis_service),
        ) -> ExecutiveReport:
            return service.analyze_company("Petrobras")
    """
    researcher = ResearcherAgent(use_rag=True)
    analyst = AnalystAgent()
    reporter = ReportAgent()
    return AnalysisService(
        researcher=researcher,
        analyst=analyst,
        reporter=reporter,
    )


def get_audit_logger() -> AuditLogger:
    """Return a new instance of the AuditLogger.

    Returns:
        An :class:`~infrastructure.audit_logger.AuditLogger` instance.
    """
    return AuditLogger()

