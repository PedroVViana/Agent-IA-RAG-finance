"""Vector store management for the FinanceAI RAG pipeline.

Encapsulates all ChromaDB interactions: creating a new collection from
documents, and loading an existing persisted collection for retrieval.

Embedding model: ``GoogleGenerativeAIEmbeddings(model="models/embedding-001")``
Persistence:     ``data/vector_db`` (configurable via ``CHROMA_PERSIST_DIR``)

Design decisions:
    * Embedding construction is isolated in ``_build_embeddings()`` so it can
      be swapped without touching caller code.
    * ``create_vectorstore`` always overwrites the existing collection so that
      re-ingestion is idempotent.
    * ``load_vectorstore`` raises :class:`~domain.exceptions.InfrastructureException`
      if the persisted directory does not exist yet, giving callers a clear
      signal that ingestion must run first.

Example::

    from rag.vectorstore import create_vectorstore, load_vectorstore

    store = create_vectorstore(chunks)
    store = load_vectorstore()
    results = store.similarity_search("receita líquida", k=4)
"""

from pathlib import Path

from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore

from app.config import settings
from domain.exceptions import ConfigurationException, InfrastructureException
from infrastructure.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _build_embeddings() -> GoogleGenerativeAIEmbeddings:
    """Instantiate the Google Generative AI embedding model.

    Returns:
        A ready-to-use :class:`~langchain_google_genai.GoogleGenerativeAIEmbeddings`
        instance.

    Raises:
        ConfigurationException: If ``GEMINI_API_KEY`` is not set in the
            environment or ``.env`` file.
    """
    if not settings.GEMINI_API_KEY:
        raise ConfigurationException(
            "GEMINI_API_KEY não configurada. "
            "Defina a variável no arquivo .env ou no ambiente antes de usar o RAG."
        )

    return GoogleGenerativeAIEmbeddings(
        model="models/embedding-001",
        google_api_key=settings.GEMINI_API_KEY,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def create_vectorstore(documents: list[Document]) -> VectorStore:
    """Embed *documents* and persist them to the ChromaDB vector store.

    If a collection with the same name already exists it will be replaced,
    making this operation idempotent — safe to call on every ingestion run.

    Args:
        documents: Text chunks produced by :func:`~rag.chunker.split_documents`.

    Returns:
        The populated :class:`~langchain_chroma.Chroma` vector store instance.

    Raises:
        ConfigurationException: If ``GEMINI_API_KEY`` is missing.
        InfrastructureException: If ChromaDB cannot persist to disk.
    """
    embeddings = _build_embeddings()
    persist_dir = str(Path(settings.CHROMA_PERSIST_DIR).resolve())

    logger.info(
        "Creating vector store: collection=%r, persist_dir=%r, documents=%d.",
        settings.CHROMA_COLLECTION_NAME,
        persist_dir,
        len(documents),
    )

    try:
        vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=embeddings,
            collection_name=settings.CHROMA_COLLECTION_NAME,
            persist_directory=persist_dir,
        )
    except Exception as exc:
        raise InfrastructureException(
            f"Falha ao criar o vector store: {exc}"
        ) from exc

    logger.info("Vector store criado e persistido em %r.", persist_dir)
    return vectorstore


def load_vectorstore() -> VectorStore:
    """Load a previously persisted ChromaDB vector store from disk.

    Returns:
        A :class:`~langchain_chroma.Chroma` instance connected to the
        persisted collection.

    Raises:
        ConfigurationException: If ``GEMINI_API_KEY`` is missing.
        InfrastructureException: If the persistence directory does not exist,
            meaning ingestion has not been executed yet.
    """
    embeddings = _build_embeddings()
    persist_dir = Path(settings.CHROMA_PERSIST_DIR).resolve()

    if not persist_dir.exists():
        raise InfrastructureException(
            f"Diretório de persistência não encontrado: '{persist_dir}'. "
            "Execute POST /documents/ingest antes de realizar buscas."
        )

    logger.info(
        "Loading vector store from %r (collection=%r).",
        str(persist_dir),
        settings.CHROMA_COLLECTION_NAME,
    )

    try:
        vectorstore = Chroma(
            collection_name=settings.CHROMA_COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=str(persist_dir),
        )
    except Exception as exc:
        raise InfrastructureException(
            f"Falha ao carregar o vector store: {exc}"
        ) from exc

    return vectorstore
