"""Domain schemas for FinanceAI API.

All public-facing data contracts are defined here using Pydantic v2 models.
No business logic lives inside these classes.
"""

from typing import Any
from uuid import UUID
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Sprint 1 — General
# ---------------------------------------------------------------------------


class HealthResponse(BaseModel):
    """Response schema for the health-check endpoint.

    Attributes:
        status: Current operational status of the service.
        service: Human-readable name of the service.
        version: Running semantic version.
        environment: Deployment environment identifier.
    """

    status: str = Field(..., description="Operational status of the service.")
    service: str = Field(..., description="Name of the service.")
    version: str = Field(..., description="Current semantic version.")
    environment: str = Field(..., description="Deployment environment.")

    model_config = {"json_schema_extra": {"example": {
        "status": "healthy",
        "service": "FinanceAI",
        "version": "0.1.0",
        "environment": "development",
    }}}


# ---------------------------------------------------------------------------
# Sprint 2 — RAG Foundation
# ---------------------------------------------------------------------------


class IngestionResponse(BaseModel):
    """Response schema for the document ingestion endpoint.

    Attributes:
        files_processed: Number of PDF files successfully processed.
        documents_loaded: Total number of document pages/objects loaded.
        chunks_created: Total number of text chunks stored in the vector DB.
    """

    files_processed: int = Field(..., description="Number of PDF files processed.", ge=0)
    documents_loaded: int = Field(..., description="Total document pages loaded.", ge=0)
    chunks_created: int = Field(..., description="Total text chunks stored.", ge=0)

    model_config = {"json_schema_extra": {"example": {
        "files_processed": 3,
        "documents_loaded": 210,
        "chunks_created": 430,
    }}}


class SearchResponse(BaseModel):
    """Response schema for the semantic search endpoint.

    Attributes:
        query: The original search query string.
        results: List of text excerpts retrieved from the vector store.
    """

    query: str = Field(..., description="The search query string.")
    results: list[str] = Field(..., description="Retrieved text chunks.")

    model_config = {"json_schema_extra": {"example": {
        "query": "receita líquida petrobras",
        "results": [
            "A receita líquida da Petrobras no trimestre...",
            "Os resultados operacionais demonstram...",
        ],
    }}}


# ---------------------------------------------------------------------------
# Sprint 3 — Specialized Agents
# ---------------------------------------------------------------------------


class FinancialData(BaseModel):
    """Raw financial data extracted or retrieved for a company.

    Attributes:
        company: Company name or identifier.
        revenue: Total revenue figure (free-text, e.g. "R$ 500 bilhões").
        profit: Net profit figure.
        debt: Total debt figure.
        equity: Total equity figure.
    """

    company: str = Field(..., description="Company name.")
    revenue: str | None = Field(None, description="Total revenue figure.")
    profit: str | None = Field(None, description="Net profit figure.")
    debt: str | None = Field(None, description="Total debt figure.")
    equity: str | None = Field(None, description="Total equity figure.")

    model_config = {"json_schema_extra": {"example": {
        "company": "Petrobras",
        "revenue": "R$ 500 bilhões",
        "profit": "R$ 120 bilhões",
        "debt": "R$ 80 bilhões",
        "equity": "R$ 300 bilhões",
    }}}


class FinancialAnalysis(BaseModel):
    """Structured financial analysis produced by the AnalystAgent.

    Attributes:
        liquidity: Liquidity assessment (e.g. "Alta", "Moderada", "Baixa").
        profitability: Profitability assessment.
        debt_level: Debt level assessment.
        strengths: List of identified financial strengths.
        risks: List of identified financial risks.
    """

    liquidity: str = Field(..., description="Liquidity assessment.")
    profitability: str = Field(..., description="Profitability assessment.")
    debt_level: str = Field(..., description="Debt level assessment.")
    strengths: list[str] = Field(..., description="Identified financial strengths.")
    risks: list[str] = Field(..., description="Identified financial risks.")

    model_config = {"json_schema_extra": {"example": {
        "liquidity": "Alta",
        "profitability": "Alta",
        "debt_level": "Saudável",
        "strengths": ["Receita robusta", "Boa cobertura de dívida"],
        "risks": ["Exposição a câmbio", "Volatilidade do petróleo"],
    }}}


class ExecutiveReport(BaseModel):
    """Full executive report produced by the ReportAgent.

    Attributes:
        company: Company name.
        summary: High-level executive summary paragraph.
        analysis: Detailed structured financial analysis.
        recommendations: Actionable strategic recommendations.
    """

    company: str = Field(..., description="Company name.")
    summary: str = Field(..., description="Executive summary paragraph.")
    analysis: FinancialAnalysis = Field(..., description="Structured financial analysis.")
    recommendations: list[str] = Field(..., description="Strategic recommendations.")

    model_config = {"json_schema_extra": {"example": {
        "company": "Petrobras",
        "summary": "A Petrobras apresenta fundamentos financeiros sólidos...",
        "analysis": {
            "liquidity": "Alta",
            "profitability": "Alta",
            "debt_level": "Saudável",
            "strengths": ["Receita robusta"],
            "risks": ["Volatilidade do petróleo"],
        },
        "recommendations": ["Manter investimentos em exploração"],
    }}}


class AnalysisRequest(BaseModel):
    """Request schema for the financial analysis endpoints.

    Attributes:
        company: Company name to analyse (e.g. ``"Petrobras"``).
    """

    company: str = Field(
        ...,
        description="Company name to analyse.",
        min_length=2,
        max_length=120,
    )

    model_config = {"json_schema_extra": {"example": {"company": "Petrobras"}}}


class AnalysisAPIResponse(BaseModel):
    """Structured response schema for the analyses endpoint.

    Attributes:
        analysis_id: Unique analysis transaction identifier.
        company: Company name analysed.
        status: Progress state ("completed" or "completed_with_errors").
        financial_data: Extracted raw financial figures, if available.
        analysis: Structured financial indicators and rules output, if available.
        report: Final synthesized executive text and recommendations, if available.
        errors: List of accumulated non-fatal errors during graph execution.
        processing_time_seconds: Processing duration in seconds.
    """


    analysis_id: UUID = Field(..., description="Unique transaction ID.")
    company: str = Field(..., description="Company name.")
    status: str = Field(..., description="Pipeline execution status.")
    financial_data: dict[str, Any] | None = Field(None, description="Extracted raw metrics.")
    analysis: dict[str, Any] | None = Field(None, description="Structured evaluations.")
    report: dict[str, Any] | None = Field(None, description="Synthesized executive report.")
    errors: list[str] = Field(default_factory=list, description="Accumulated pipeline errors.")
    processing_time_seconds: float = Field(..., description="Processing time in seconds.")
    audit_file: str | None = Field(None, description="Path of the saved audit log file.")

    model_config = {"json_schema_extra": {"example": {
        "analysis_id": "9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d",
        "company": "Petrobras",
        "status": "completed",
        "financial_data": {
            "company": "Petrobras",
            "revenue": "R$ 500 bilhões",
            "profit": "R$ 120 bilhões",
            "debt": "R$ 80 bilhões",
            "equity": "R$ 300 bilhões",
        },
        "analysis": {
            "liquidity": "Alta",
            "profitability": "Alta",
            "debt_level": "Saudável",
            "strengths": ["Receita robusta"],
            "risks": ["Exposição a câmbio"],
        },
        "report": {
            "company": "Petrobras",
            "summary": "A Petrobras apresenta fundamentos sólidos...",
            "analysis": {
                "liquidity": "Alta",
                "profitability": "Alta",
                "debt_level": "Saudável",
                "strengths": ["Receita robusta"],
                "risks": ["Exposição a câmbio"],
            },
            "recommendations": ["Manter estratégia atual."],
        },
        "errors": [],
        "processing_time_seconds": 1.23,
    }}}
