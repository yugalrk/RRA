"""Embeddings module for the RAG application.

This module provides embedding functionality using sentence-transformers
to convert text into vector representations for semantic search.
"""

from typing import List, Optional

from langchain_core.embeddings import Embeddings
from langchain_ollama import OllamaEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings

from rag.config import get_settings
from rag.logging_ import get_logger

logger = get_logger(__name__)


class CustomHuggingFaceEmbeddings(Embeddings):
    """Custom HuggingFace embeddings wrapper with better error handling."""

    def __init__(
        self,
        model_name: str,
        model_kwargs: Optional[dict] = None,
        encode_kwargs: Optional[dict] = None,
        cache_folder: Optional[str] = None,
    ):
        """Initialize the embeddings model.

        Args:
            model_name: Name of the HuggingFace model to use.
            model_kwargs: Additional kwargs for the model.
            encode_kwargs: Additional kwargs for encoding.
            cache_folder: Folder to cache the model.
        """
        self.model_name = model_name
        self.model_kwargs = model_kwargs or {}
        self.encode_kwargs = encode_kwargs or {"normalize_embeddings": True}
        self.cache_folder = cache_folder

        logger.info(f"Initializing HuggingFace embeddings: {model_name}")

        # Set device
        settings = get_settings()
        if "device" not in self.model_kwargs:
            self.model_kwargs["device"] = settings.embeddings_device

        # Create the embeddings model
        self.embeddings_model = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs=self.model_kwargs,
            encode_kwargs=self.encode_kwargs,
            cache_folder=cache_folder,
        )

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of documents.

        Args:
            texts: List of text strings to embed.

        Returns:
            List of embedding vectors.
        """
        try:
            embeddings = self.embeddings_model.embed_documents(texts)
            logger.debug(f"Embedded {len(texts)} document(s)")
            return embeddings
        except Exception as e:
            logger.error(f"Error embedding documents: {e}")
            raise

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query.

        Args:
            text: Text string to embed.

        Returns:
            Embedding vector.
        """
        try:
            embedding = self.embeddings_model.embed_query(text)
            logger.debug("Embedded query")
            return embedding
        except Exception as e:
            logger.error(f"Error embedding query: {e}")
            raise

    async def aembed_documents(self, texts: List[str]) -> List[List[float]]:
        """Async embed a list of documents.

        Args:
            texts: List of text strings to embed.

        Returns:
            List of embedding vectors.
        """
        return self.embed_documents(texts)

    async def aembed_query(self, text: str) -> List[float]:
        """Async embed a single query.

        Args:
            text: Text string to embed.

        Returns:
            Embedding vector.
        """
        return self.embed_query(text)


def get_embeddings_model(
    model_name: Optional[str] = None,
    device: Optional[str] = None,
) -> Embeddings:
    """Get an embeddings model based on settings.

    Args:
        model_name: Optional override for the model name.
        device: Optional override for the device (cpu/cuda).

    Returns:
        An embeddings model instance.

    Raises:
        ValueError: If no valid embeddings provider is configured.
    """
    settings = get_settings()

    model_name = model_name or settings.embeddings_model
    device = device or settings.embeddings_device

    logger.info(f"Creating embeddings model: {model_name} on {device}")

    try:
        embeddings = CustomHuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": device},
            encode_kwargs={"normalize_embeddings": True},
        )

        # Test the embeddings
        test_embedding = embeddings.embed_query("test")
        logger.info(f"Embeddings model initialized. Dimension: {len(test_embedding)}")

        return embeddings

    except Exception as e:
        logger.error(f"Failed to initialize embeddings model: {e}")
        raise


class OllamaEmbeddingsWrapper(Embeddings):
    """Wrapper for Ollama embeddings with async support."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "nomic-embed-text",
    ):
        """Initialize Ollama embeddings.

        Args:
            base_url: Base URL for the Ollama API.
            model: Name of the Ollama model to use.
        """
        self.base_url = base_url
        self.model = model

        logger.info(f"Initializing Ollama embeddings: {model} at {base_url}")

        self._embeddings = OllamaEmbeddings(
            base_url=base_url,
            model=model,
        )

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of documents.

        Args:
            texts: List of text strings to embed.

        Returns:
            List of embedding vectors.
        """
        return self._embeddings.embed_documents(texts)

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query.

        Args:
            text: Text string to embed.

        Returns:
            Embedding vector.
        """
        return self._embeddings.embed_query(text)

    async def aembed_documents(self, texts: List[str]) -> List[List[float]]:
        """Async embed a list of documents."""
        return self.embed_documents(texts)

    async def aembed_query(self, text: str) -> List[float]:
        """Async embed a single query."""
        return self.embed_query(text)


def get_ollama_embeddings(
    base_url: Optional[str] = None,
    model: Optional[str] = None,
) -> OllamaEmbeddingsWrapper:
    """Get an Ollama embeddings model.

    Args:
        base_url: Base URL for Ollama API.
        model: Model name to use.

    Returns:
        Ollama embeddings wrapper instance.
    """
    settings = get_settings()

    base_url = base_url or settings.ollama_base_url
    model = model or "nomic-embed-text"  # Default Ollama embedding model

    logger.info(f"Creating Ollama embeddings: {model}")

    return OllamaEmbeddingsWrapper(base_url=base_url, model=model)
