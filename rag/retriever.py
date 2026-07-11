"""Semantic retrieval module for the FinanceAI RAG pipeline.

Provides :func:`search_documents`, the single public entry-point for querying
the ChromaDB vector store with a natural-language query string.

Design:
    * Loads the persisted vector store on every call (ChromaDB is fast enough
      for the load; connection pooling is left for Sprint 5 observability work).
    * Delegates embedding and similarity search entirely to LangChain / ChromaDB,
      keeping this module thin and focused on its single responsibility.

Example::

    from rag.retriever import search_documents

    docs = search_documents("receita líquida Petrobras Q3 2023", k=4)
    for doc in docs:
        print(doc.page_content[:200])
"""

from langchain_core.documents import Document

from domain.exceptions import ConfigurationException, InfrastructureException
from infrastructure.logger import get_logger
from rag.vectorstore import load_vectorstore

logger = get_logger(__name__)


def search_documents(query: str, k: int = 4) -> list[Document]:
    """Retrieve the *k* most semantically similar chunks for *query*.

    Loads the persisted ChromaDB collection, embeds *query* with the same
    Google Generative AI embedding model used during ingestion, and returns
    the top-*k* results ranked by cosine similarity.

    Args:
        query: Natural-language search string (e.g.
            ``"receita líquida Petrobras"``)
        k: Maximum number of chunks to return. Defaults to ``4``.

    Returns:
        A list of :class:`~langchain_core.documents.Document` objects ordered
        by descending similarity. The list may be shorter than *k* if the
        vector store contains fewer documents.

    Raises:
        ConfigurationException: If ``GEMINI_API_KEY`` is not configured.
        InfrastructureException: If the vector store has not been initialised
            (i.e. ingestion has not been run yet).

    Example::

        results = search_documents("EBITDA ajustado", k=3)
        texts = [doc.page_content for doc in results]
    """
    if not query or not query.strip():
        logger.warning("search_documents recebeu query vazia — retornando lista vazia.")
        return []

    logger.info("Buscando: query=%r, k=%d.", query, k)

    vectorstore = load_vectorstore()
    results = vectorstore.similarity_search(query, k=k)

    logger.info("Busca concluída: %d resultado(s) retornado(s).", len(results))
    return results
