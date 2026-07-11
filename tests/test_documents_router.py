"""Tests for the documents router (app/routers/documents.py).

Sprint 7 — Testing, Quality & Robustness.
"""

from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient
from langchain_core.documents import Document


def _make_doc(content: str = "Financial excerpt.", source: str = "report.pdf") -> Document:
    return Document(page_content=content, metadata={"source": source, "page": 0})


# ---------------------------------------------------------------------------
# API endpoints — /documents/search
# ---------------------------------------------------------------------------

class TestSearchEndpoint:
    """Integration tests for GET /documents/search via TestClient."""

    @patch("rag.retriever.load_vectorstore")
    def test_search_endpoint_returns_200(self, mock_load: MagicMock, client: TestClient) -> None:
        """Endpoint must return 200 and correct structure when store is available."""
        mock_vs = MagicMock()
        mock_vs.similarity_search.return_value = [_make_doc("Resultado 1"), _make_doc("Resultado 2")]
        mock_load.return_value = mock_vs

        response = client.get("/documents/search?query=lucro+operacional")

        assert response.status_code == 200
        body = response.json()
        assert body["query"] == "lucro operacional"
        assert len(body["results"]) == 2

    def test_search_endpoint_returns_422_without_query(self, client: TestClient) -> None:
        """Endpoint must return 422 when query parameter is absent."""
        response = client.get("/documents/search")
        assert response.status_code == 422

    @patch("rag.retriever.load_vectorstore")
    def test_search_endpoint_propagates_missing_key_as_422(
        self, mock_load: MagicMock, client: TestClient
    ) -> None:
        """ConfigurationException must translate to HTTP 422."""
        from domain.exceptions import ConfigurationException

        mock_load.side_effect = ConfigurationException("GEMINI_API_KEY não configurada.")

        response = client.get("/documents/search?query=teste")
        assert response.status_code == 422


# ---------------------------------------------------------------------------
# API endpoints — /documents/ingest
# ---------------------------------------------------------------------------

class TestIngestEndpoint:
    """Integration tests for POST /documents/ingest via TestClient."""

    @patch("rag.ingestor.create_vectorstore")
    @patch("rag.ingestor.split_documents")
    @patch("rag.ingestor._load_pdf")
    def test_ingest_endpoint_returns_correct_stats(
        self,
        mock_load: MagicMock,
        mock_split: MagicMock,
        mock_store: MagicMock,
        tmp_path,
        client: TestClient,
    ) -> None:
        """POST /documents/ingest must return IngestionResponse structure."""
        import app.config as cfg_module

        # Create a dummy PDF
        (tmp_path / "test.pdf").write_bytes(b"%PDF-1.4")
        original_dir = cfg_module.settings.RAW_REPORTS_DIR
        try:
            cfg_module.settings.RAW_REPORTS_DIR = str(tmp_path)

            pages = [_make_doc(f"Page {i}") for i in range(3)]
            chunks = [_make_doc(f"Chunk {i}") for i in range(6)]
            mock_load.return_value = pages
            mock_split.return_value = chunks
            mock_store.return_value = MagicMock()

            response = client.post("/documents/ingest")

            assert response.status_code == 200
            body = response.json()
            assert body["files_processed"] == 1
            assert body["documents_loaded"] == 3
            assert body["chunks_created"] == 6
        finally:
            cfg_module.settings.RAW_REPORTS_DIR = original_dir
