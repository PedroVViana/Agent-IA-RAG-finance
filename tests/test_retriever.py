"""Tests for the semantic retriever (rag/retriever.py) and related layers.

All external dependencies (ChromaDB, Google embeddings, filesystem) are mocked
so tests run offline without any API key or database.
"""

import pytest
from unittest.mock import MagicMock, patch

from langchain_core.documents import Document


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_doc(content: str = "Financial excerpt.", source: str = "report.pdf") -> Document:
    return Document(page_content=content, metadata={"source": source, "page": 0})


# ---------------------------------------------------------------------------
# search_documents — happy path
# ---------------------------------------------------------------------------


class TestSearchDocumentsHappyPath:
    """Tests for normal retrieval behaviour."""

    @patch("rag.retriever.load_vectorstore")
    def test_returns_list_of_documents(self, mock_load: MagicMock) -> None:
        """search_documents must return the docs produced by similarity_search."""
        from rag.retriever import search_documents

        docs = [_make_doc(f"Result {i}") for i in range(4)]
        mock_vs = MagicMock()
        mock_vs.similarity_search.return_value = docs
        mock_load.return_value = mock_vs

        results = search_documents("receita líquida", k=4)

        assert results == docs
        mock_vs.similarity_search.assert_called_once_with("receita líquida", k=4)

    @patch("rag.retriever.load_vectorstore")
    def test_respects_k_parameter(self, mock_load: MagicMock) -> None:
        """The k argument must be forwarded to similarity_search."""
        from rag.retriever import search_documents

        mock_vs = MagicMock()
        mock_vs.similarity_search.return_value = [_make_doc()]
        mock_load.return_value = mock_vs

        search_documents("EBITDA", k=2)

        mock_vs.similarity_search.assert_called_once_with("EBITDA", k=2)

    @patch("rag.retriever.load_vectorstore")
    def test_empty_query_returns_empty_list(self, mock_load: MagicMock) -> None:
        """An empty or whitespace query must return [] without calling the store."""
        from rag.retriever import search_documents

        results = search_documents("   ", k=4)

        assert results == []
        mock_load.assert_not_called()

    @patch("rag.retriever.load_vectorstore")
    def test_returns_fewer_results_than_k_when_store_is_small(
        self, mock_load: MagicMock
    ) -> None:
        """If the store has fewer docs than k, the list must still be returned."""
        from rag.retriever import search_documents

        mock_vs = MagicMock()
        mock_vs.similarity_search.return_value = [_make_doc()]
        mock_load.return_value = mock_vs

        results = search_documents("query", k=10)

        assert len(results) == 1


# ---------------------------------------------------------------------------
# search_documents — configuration error (missing API key)
# ---------------------------------------------------------------------------


class TestSearchDocumentsMissingApiKey:
    """Verifies that ConfigurationException propagates correctly."""

    @patch("rag.retriever.load_vectorstore")
    def test_propagates_configuration_exception(self, mock_load: MagicMock) -> None:
        """ConfigurationException raised by load_vectorstore must not be swallowed."""
        from rag.retriever import search_documents
        from domain.exceptions import ConfigurationException

        mock_load.side_effect = ConfigurationException("GEMINI_API_KEY não configurada.")

        with pytest.raises(ConfigurationException, match="GEMINI_API_KEY"):
            search_documents("margem líquida")


# ---------------------------------------------------------------------------
# search_documents — infrastructure error (store not initialised)
# ---------------------------------------------------------------------------


class TestSearchDocumentsInfrastructureError:
    """Verifies that InfrastructureException propagates correctly."""

    @patch("rag.retriever.load_vectorstore")
    def test_propagates_infrastructure_exception(self, mock_load: MagicMock) -> None:
        """InfrastructureException from load_vectorstore must bubble up."""
        from rag.retriever import search_documents
        from domain.exceptions import InfrastructureException

        mock_load.side_effect = InfrastructureException("Vector store não inicializado.")

        with pytest.raises(InfrastructureException, match="não inicializado"):
            search_documents("dividendos")


# ---------------------------------------------------------------------------
# vectorstore — missing API key guard
# ---------------------------------------------------------------------------


class TestVectorstoreApiKeyGuard:
    """Unit tests for the GEMINI_API_KEY validation inside vectorstore.py."""

    def test_build_embeddings_raises_when_key_missing(self) -> None:
        """_build_embeddings must raise ConfigurationException when key is empty."""
        from domain.exceptions import ConfigurationException
        from rag.vectorstore import _build_embeddings
        import app.config as cfg_module

        original_key = cfg_module.settings.GEMINI_API_KEY
        try:
            cfg_module.settings.GEMINI_API_KEY = ""
            with pytest.raises(ConfigurationException, match="GEMINI_API_KEY"):
                _build_embeddings()
        finally:
            cfg_module.settings.GEMINI_API_KEY = original_key

    def test_load_vectorstore_raises_when_key_missing(self) -> None:
        """load_vectorstore must raise ConfigurationException before hitting FS."""
        from domain.exceptions import ConfigurationException
        from rag.vectorstore import load_vectorstore
        import app.config as cfg_module

        original_key = cfg_module.settings.GEMINI_API_KEY
        try:
            cfg_module.settings.GEMINI_API_KEY = ""
            with pytest.raises(ConfigurationException, match="GEMINI_API_KEY"):
                load_vectorstore()
        finally:
            cfg_module.settings.GEMINI_API_KEY = original_key

    def test_create_vectorstore_raises_when_key_missing(self) -> None:
        """create_vectorstore must raise ConfigurationException before embedding."""
        from domain.exceptions import ConfigurationException
        from rag.vectorstore import create_vectorstore
        import app.config as cfg_module

        original_key = cfg_module.settings.GEMINI_API_KEY
        try:
            cfg_module.settings.GEMINI_API_KEY = ""
            with pytest.raises(ConfigurationException, match="GEMINI_API_KEY"):
                create_vectorstore([_make_doc()])
        finally:
            cfg_module.settings.GEMINI_API_KEY = original_key


# ---------------------------------------------------------------------------
# vectorstore — persistence path guard
# ---------------------------------------------------------------------------


class TestVectorstorePersistenceGuard:
    """Verifies that load_vectorstore raises when persist directory is missing."""

    @patch("rag.vectorstore._build_embeddings")
    def test_load_raises_infrastructure_exception_for_missing_dir(
        self, mock_embed: MagicMock
    ) -> None:
        """load_vectorstore must raise InfrastructureException if dir is absent."""
        from domain.exceptions import InfrastructureException
        from rag.vectorstore import load_vectorstore
        import app.config as cfg_module

        mock_embed.return_value = MagicMock()
        original_dir = cfg_module.settings.CHROMA_PERSIST_DIR
        try:
            cfg_module.settings.CHROMA_PERSIST_DIR = "/tmp/nonexistent_financeai_xyz"
            with pytest.raises(InfrastructureException):
                load_vectorstore()
        finally:
            cfg_module.settings.CHROMA_PERSIST_DIR = original_dir



