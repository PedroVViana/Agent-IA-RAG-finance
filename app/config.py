"""Application configuration module.

Loads settings from environment variables and .env file using pydantic-settings.
Exposes a singleton `settings` instance for application-wide use.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables.

    Attributes:
        PROJECT_NAME: Human-readable name of the project.
        VERSION: Current semantic version of the application.
        ENVIRONMENT: Deployment environment (development, staging, production).
        DEBUG: Whether debug mode is enabled.
        LOG_LEVEL: Logging verbosity level.
        GEMINI_API_KEY: Google Gemini API key used for embeddings (Sprint 2+).
        CHROMA_PERSIST_DIR: Path to the ChromaDB persistence directory.
        RAW_REPORTS_DIR: Path to the directory containing raw PDF reports.
        CHROMA_COLLECTION_NAME: Name of the ChromaDB collection.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    # Sprint 1 fields
    PROJECT_NAME: str = "FinanceAI"
    VERSION: str = "0.1.0"
    ENVIRONMENT: str = "development"
    DEBUG: bool = True
    LOG_LEVEL: str = "INFO"

    # Sprint 2 — RAG fields
    GEMINI_API_KEY: str = ""
    CHROMA_PERSIST_DIR: str = "data/vector_db"
    RAW_REPORTS_DIR: str = "data/raw_reports"
    CHROMA_COLLECTION_NAME: str = "financeai_documents"


# Singleton instance — import this throughout the application
settings = Settings()
