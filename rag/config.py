"""Configuration management for the RAG application."""

from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings with environment variable support."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application settings
    app_name: str = "RAG Application"
    app_version: str = "1.0.0"
    debug: bool = False

    # API settings
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_reload: bool = False

    # Document settings
    documents_dir: Path = Field(default=Path("documents"))
    supported_extensions: list[str] = [".txt", ".md", ".pdf", ".docx", ".html"]

    # Chunking settings
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # Embeddings settings
    embeddings_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embeddings_device: str = "cpu"

    # Vector store settings
    vector_store_type: str = "chroma"
    persist_directory: Path = Field(default=Path("data/chroma_db"))

    # Ollama settings
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"
    ollama_temperature: float = 0.1
    ollama_num_ctx: int = 4096

    # RAG settings
    top_k: int = 4
    retrieval_threshold: Optional[float] = None

    # Logging
    log_level: str = "INFO"
    log_file: Optional[Path] = None


# Global settings instance
settings = Settings()


def get_settings() -> Settings:
    """Get the application settings."""
    return settings
