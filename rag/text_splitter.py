"""Text chunking utilities for the RAG application.

This module provides text splitting functionality to break documents
into smaller, manageable chunks for embedding and retrieval.
"""

from typing import List, Optional

from langchain_core.documents import Document
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    MarkdownHeaderTextSplitter,
    Language,
)

from rag.config import get_settings
from rag.logging_ import get_logger

logger = get_logger(__name__)


class TextChunker:
    """A text splitter that breaks documents into smaller chunks."""

    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        separators: Optional[List[str]] = None,
    ):
        """Initialize the text chunker.

        Args:
            chunk_size: Maximum size of each chunk in characters.
                       Defaults to settings.chunk_size.
            chunk_overlap: Overlap between chunks in characters.
                          Defaults to settings.chunk_overlap.
            separators: List of separator strings to use for splitting.
        """
        settings = get_settings()
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
        self.separators = separators or self._get_default_separators()

    def _get_default_separators(self) -> List[str]:
        """Get default separators for text splitting.

        Returns:
            List of separator strings in priority order.
        """
        return [
            "\n\n",  # Paragraphs
            "\n",    # Lines
            " ",     # Words
            "",      # Characters
        ]

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """Split a list of documents into smaller chunks.

        Args:
            documents: List of documents to split.

        Returns:
            List of chunked documents.
        """
        if not documents:
            logger.warning("No documents provided to split")
            return []

        logger.info(f"Splitting {len(documents)} document(s)")

        # Use RecursiveCharacterTextSplitter for general text
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self.separators,
            length_function=len,
            add_start_index=True,
        )

        chunks = text_splitter.split_documents(documents)

        logger.info(f"Created {len(chunks)} chunk(s)")
        return chunks

    def split_text(self, text: str, metadata: Optional[dict] = None) -> List[Document]:
        """Split raw text into chunks.

        Args:
            text: The raw text to split.
            metadata: Optional metadata to add to each chunk.

        Returns:
            List of chunked documents.
        """
        if not text:
            logger.warning("Empty text provided to split")
            return []

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self.separators,
            length_function=len,
            add_start_index=True,
        )

        chunks = text_splitter.split_text(text)

        # Convert to Document objects
        documents = []
        for i, chunk in enumerate(chunks):
            doc_metadata = metadata.copy() if metadata else {}
            doc_metadata["chunk_index"] = i

            documents.append(
                Document(
                    page_content=chunk,
                    metadata=doc_metadata,
                )
            )

        logger.info(f"Split text into {len(documents)} chunk(s)")
        return documents


class MarkdownTextSplitter:
    """A specialized splitter for Markdown documents."""

    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ):
        """Initialize the Markdown text splitter.

        Args:
            chunk_size: Maximum size of each chunk in characters.
            chunk_overlap: Overlap between chunks in characters.
        """
        settings = get_settings()
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap

        # Define Markdown headers to split on
        self.headers_to_split_on = [
            ("#", "Header 1"),
            ("##", "Header 2"),
            ("###", "Header 3"),
            ("####", "Header 4"),
        ]

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """Split Markdown documents by headers first, then by character.

        Args:
            documents: List of Markdown documents to split.

        Returns:
            List of chunked documents.
        """
        if not documents:
            logger.warning("No documents provided to split")
            return []

        logger.info(f"Splitting {len(documents)} Markdown document(s)")

        # First split by headers
        markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=self.headers_to_split_on,
            return_each_line=False,
        )

        # Then split by character
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            add_start_index=True,
        )

        all_chunks = []

        for doc in documents:
            # Split by headers
            header_chunks = markdown_splitter.split_text(doc.page_content)

            # Then split each header chunk by character
            for chunk in header_chunks:
                text_chunks = text_splitter.split_text(chunk.page_content)
                for text_chunk in text_chunks:
                    all_chunks.append(
                        Document(
                            page_content=text_chunk.page_content,
                            metadata={**doc.metadata, **chunk.metadata},
                        )
                    )

        logger.info(f"Created {len(all_chunks)} chunk(s) from Markdown")
        return all_chunks
