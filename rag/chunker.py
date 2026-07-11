"""Document chunking module for the FinanceAI RAG pipeline.

Converts raw :class:`~langchain_core.documents.Document` objects into
fixed-size, overlapping text chunks suitable for embedding and vector search.

Chunking strategy:
    - Splitter:  :class:`~langchain.text_splitter.RecursiveCharacterTextSplitter`
    - Chunk size: 1 000 characters
    - Overlap:     200 characters

Example::

    from rag.chunker import split_documents
    chunks = split_documents(raw_docs)
    print(f"Created {len(chunks)} chunks from {len(raw_docs)} pages.")
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from infrastructure.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_CHUNK_SIZE: int = 1_000
_CHUNK_OVERLAP: int = 200


def split_documents(documents: list[Document]) -> list[Document]:
    """Split a list of documents into fixed-size, overlapping text chunks.

    Uses :class:`~langchain.text_splitter.RecursiveCharacterTextSplitter`
    which attempts to split on paragraphs, sentences, words, and characters
    in that order, keeping semantic units together as much as possible.

    Args:
        documents: Raw documents returned by a document loader (e.g.
            :class:`~langchain_community.document_loaders.PyPDFLoader`).

    Returns:
        A list of :class:`~langchain_core.documents.Document` objects where
        each item represents one text chunk, preserving the original metadata
        (source file path, page number, etc.).

    Example::

        from rag.chunker import split_documents
        chunks = split_documents(raw_pages)
        # chunks[0].metadata["source"] == "/path/to/report.pdf"
    """
    if not documents:
        logger.warning("split_documents called with an empty document list.")
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=_CHUNK_SIZE,
        chunk_overlap=_CHUNK_OVERLAP,
        length_function=len,
        add_start_index=True,
    )

    chunks = splitter.split_documents(documents)
    logger.info(
        "Chunking complete: %d pages → %d chunks (size=%d, overlap=%d).",
        len(documents),
        len(chunks),
        _CHUNK_SIZE,
        _CHUNK_OVERLAP,
    )
    return chunks
