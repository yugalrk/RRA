"""RAG - Production-ready RAG application using Ollama."""

__version__ = "1.0.0"

from rag.config import Settings, get_settings
from rag.pipeline import RAGPipeline, create_rag_pipeline

__all__ = [
    "__version__",
    "Settings",
    "get_settings",
    "RAGPipeline",
    "create_rag_pipeline",
]
