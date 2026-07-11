"""Document ingestion pipeline for the FinanceAI RAG layer.

Orchestrates the full load → chunk → embed → persist flow for financial PDF
reports stored in ``data/raw_reports/``.

Responsibilities (Single Responsibility Principle):
    * Discover PDF files in a directory.
    * Load each file using ``pypdf`` directly (no langchain-community dependency).
    * Delegate chunking to :mod:`rag.chunker`.
    * Delegate vector-store persistence to :mod:`rag.vectorstore`.
    * Return structured ingestion statistics.
    * Log all steps; skip — never crash — on malformed files.

Example::

    from rag.ingestor import ingest_documents

    stats = ingest_documents("data/raw_reports")
    # {"files_processed": 3, "documents_loaded": 210, "chunks_created": 430}
"""

from pathlib import Path

import pypdf
from langchain_core.documents import Document

from domain.exceptions import ConfigurationException, InfrastructureException
from infrastructure.logger import get_logger
from rag.chunker import split_documents
from rag.vectorstore import create_vectorstore

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

IngestionStats = dict[str, int]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _load_pdf(path: Path) -> list[Document]:
    """Load a single PDF file into a list of LangChain Documents via ``pypdf``.

    Each page of the PDF becomes one :class:`~langchain_core.documents.Document`
    with ``metadata["source"]`` set to the file path string and
    ``metadata["page"]`` containing the zero-based page index.

    Args:
        path: Absolute or relative path to the PDF file.

    Returns:
        A list of Document objects, one per page.

    Raises:
        Exception: Re-raises any pypdf error so callers can handle it.
    """
    documents: list[Document] = []
    with pypdf.PdfReader(str(path)) as reader:
        for page_index, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            documents.append(
                Document(
                    page_content=text,
                    metadata={"source": str(path), "page": page_index},
                )
            )
    return documents


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def ingest_documents(directory: str = "data/raw_reports") -> IngestionStats:
    """Discover, load, chunk, and index all PDF files in *directory*.

    Processing behaviour:
        * Files that cannot be loaded (corrupt, password-protected, etc.) are
          **skipped** with an ``ERROR`` log entry — ingestion continues.
        * Directories are processed non-recursively (top-level files only).
        * An empty directory returns zero-stats without raising an exception.

    Args:
        directory: Path to the folder containing raw PDF reports.
            Defaults to ``"data/raw_reports"``.

    Returns:
        A dictionary with three integer fields:

        .. code-block:: python

            {
                "files_processed": 3,    # PDFs successfully loaded
                "documents_loaded": 210, # total pages across all files
                "chunks_created": 430,   # chunks stored in the vector DB
            }

    Raises:
        ConfigurationException: If ``GEMINI_API_KEY`` is not set (propagated
            from :func:`~rag.vectorstore.create_vectorstore`).
        InfrastructureException: If the *directory* does not exist or the
            vector store cannot persist to disk.
    """
    raw_dir = Path(directory).resolve()

    if not raw_dir.exists():
        raise InfrastructureException(
            f"Diretório de relatórios não encontrado: '{raw_dir}'. "
            "Crie o diretório e adicione arquivos PDF antes de ingerir."
        )

    pdf_files = sorted(raw_dir.glob("*.pdf"))

    if not pdf_files:
        logger.warning(
            "Nenhum arquivo PDF encontrado em '%s'. Ingestion encerrada.", raw_dir
        )
        return {"files_processed": 0, "documents_loaded": 0, "chunks_created": 0}

    logger.info("Iniciando ingestão: %d PDF(s) encontrado(s) em '%s'.", len(pdf_files), raw_dir)

    all_documents: list[Document] = []
    files_processed: int = 0

    for pdf_path in pdf_files:
        try:
            logger.info("Carregando: %s", pdf_path.name)
            pages = _load_pdf(pdf_path)
            all_documents.extend(pages)
            files_processed += 1
            logger.info("  → %d página(s) carregada(s) de '%s'.", len(pages), pdf_path.name)
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "Falha ao carregar '%s': %s — arquivo ignorado.", pdf_path.name, exc
            )

    documents_loaded = len(all_documents)

    if not all_documents:
        logger.warning("Nenhum documento carregado com sucesso. Abortando ingestion.")
        return {
            "files_processed": files_processed,
            "documents_loaded": 0,
            "chunks_created": 0,
        }

    # Chunk
    chunks = split_documents(all_documents)
    chunks_created = len(chunks)

    # Persist
    create_vectorstore(chunks)

    stats: IngestionStats = {
        "files_processed": files_processed,
        "documents_loaded": documents_loaded,
        "chunks_created": chunks_created,
    }

    logger.info(
        "Ingestão concluída: %d arquivo(s), %d página(s), %d chunk(s).",
        files_processed,
        documents_loaded,
        chunks_created,
    )
    return stats
