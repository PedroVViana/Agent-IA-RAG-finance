"""Tests for the document ingestion pipeline (rag/ingestor.py).

Uses ``unittest.mock`` to isolate the ingestor from the filesystem,
LangChain loaders, and the vector store — keeping tests fast and
independent of external services or API keys.
"""

import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch

from langchain_core.documents import Document


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_doc(content: str = "Sample text.", source: str = "report.pdf") -> Document:
    """Create a minimal Document for test purposes."""
    return Document(page_content=content, metadata={"source": source, "page": 0})


# ---------------------------------------------------------------------------
# ingest_documents — directory validation
# ---------------------------------------------------------------------------


class TestIngestDocumentsDirectory:
    """Tests that validate directory-level behaviour."""

    def test_raises_infrastructure_exception_for_missing_directory(self) -> None:
        """Ingestor must raise InfrastructureException for a non-existent path."""
        from rag.ingestor import ingest_documents
        from domain.exceptions import InfrastructureException

        with pytest.raises(InfrastructureException):
            ingest_documents("C:/does_not_exist_financeai_sprint2_xyz/reports")

    def test_returns_zero_stats_for_empty_directory(self, tmp_path: Path) -> None:
        """An existing but PDF-less directory returns zero stats without error."""
        from rag.ingestor import ingest_documents

        stats = ingest_documents(str(tmp_path))

        assert stats["files_processed"] == 0
        assert stats["documents_loaded"] == 0
        assert stats["chunks_created"] == 0


# ---------------------------------------------------------------------------
# ingest_documents — PDF loading and chunking
# ---------------------------------------------------------------------------


class TestIngestDocumentsPipeline:
    """Tests that verify the full load → chunk → store pipeline via mocks."""

    @patch("rag.ingestor.create_vectorstore")
    @patch("rag.ingestor.split_documents")
    @patch("rag.ingestor._load_pdf")
    def test_processes_single_pdf_and_returns_correct_stats(
        self,
        mock_load: MagicMock,
        mock_split: MagicMock,
        mock_store: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Pipeline must return accurate stats when one valid PDF is present."""
        from rag.ingestor import ingest_documents

        # Create a dummy PDF file so glob finds it
        pdf_file = tmp_path / "report.pdf"
        pdf_file.write_bytes(b"%PDF-1.4 fake content")

        pages = [_make_doc(f"Page {i}") for i in range(5)]
        chunks = [_make_doc(f"Chunk {i}") for i in range(10)]

        mock_load.return_value = pages
        mock_split.return_value = chunks
        mock_store.return_value = MagicMock()

        stats = ingest_documents(str(tmp_path))

        assert stats["files_processed"] == 1
        assert stats["documents_loaded"] == 5
        assert stats["chunks_created"] == 10
        mock_load.assert_called_once()
        mock_split.assert_called_once_with(pages)
        mock_store.assert_called_once_with(chunks)

    @patch("rag.ingestor.create_vectorstore")
    @patch("rag.ingestor.split_documents")
    @patch("rag.ingestor._load_pdf")
    def test_skips_invalid_pdf_and_continues(
        self,
        mock_load: MagicMock,
        mock_split: MagicMock,
        mock_store: MagicMock,
        tmp_path: Path,
    ) -> None:
        """A corrupt PDF must be skipped; valid files must still be processed."""
        from rag.ingestor import ingest_documents

        (tmp_path / "bad.pdf").write_bytes(b"not a pdf")
        (tmp_path / "good.pdf").write_bytes(b"%PDF-1.4 valid")

        pages = [_make_doc()]

        # bad.pdf raises, good.pdf succeeds
        mock_load.side_effect = [Exception("Corrupt PDF"), pages]
        mock_split.return_value = [_make_doc("chunk")]
        mock_store.return_value = MagicMock()

        stats = ingest_documents(str(tmp_path))

        assert stats["files_processed"] == 1   # only good.pdf
        assert stats["documents_loaded"] == 1
        assert stats["chunks_created"] == 1

    @patch("rag.ingestor.create_vectorstore")
    @patch("rag.ingestor.split_documents")
    @patch("rag.ingestor._load_pdf")
    def test_returns_zero_chunks_when_all_pdfs_fail(
        self,
        mock_load: MagicMock,
        mock_split: MagicMock,
        mock_store: MagicMock,
        tmp_path: Path,
    ) -> None:
        """When every PDF fails to load, stats must be zero and store not called."""
        from rag.ingestor import ingest_documents

        (tmp_path / "broken.pdf").write_bytes(b"bad")
        mock_load.side_effect = Exception("Load failed")

        stats = ingest_documents(str(tmp_path))

        assert stats["files_processed"] == 0
        assert stats["documents_loaded"] == 0
        assert stats["chunks_created"] == 0
        mock_store.assert_not_called()


# ---------------------------------------------------------------------------
# ingest_documents — chunking (unit-level via split_documents mock)
# ---------------------------------------------------------------------------


class TestChunkingIntegration:
    """Verifies that chunker output is forwarded to the vector store."""

    @patch("rag.ingestor.create_vectorstore")
    @patch("rag.ingestor.split_documents")
    @patch("rag.ingestor._load_pdf")
    def test_chunks_are_passed_directly_to_vectorstore(
        self,
        mock_load: MagicMock,
        mock_split: MagicMock,
        mock_store: MagicMock,
        tmp_path: Path,
    ) -> None:
        """create_vectorstore must receive exactly what split_documents returns."""
        from rag.ingestor import ingest_documents

        (tmp_path / "report.pdf").write_bytes(b"%PDF-1.4")
        pages = [_make_doc()]
        chunks = [_make_doc(f"Chunk {i}") for i in range(7)]

        mock_load.return_value = pages
        mock_split.return_value = chunks
        mock_store.return_value = MagicMock()

        ingest_documents(str(tmp_path))

        mock_store.assert_called_once_with(chunks)
