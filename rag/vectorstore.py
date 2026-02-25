"""Vector store module for the RAG application.

This module provides vector store functionality using ChromaDB
to store and retrieve document embeddings.
"""

from pathlib import Path
from typing import List, Optional, Tuple

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_chroma import Chroma

from rag.config import get_settings
from rag.logging_ import get_logger

logger = get_logger(__name__)


class VectorStore:
    """A vector store for storing and retrieving document embeddings."""

    def __init__(
        self,
        embeddings: Embeddings,
        persist_directory: Optional[Path] = None,
        collection_name: str = "rag_documents",
    ):
        """Initialize the vector store.

        Args:
            embeddings: An embeddings model to use.
            persist_directory: Directory to persist the vector store.
            collection_name: Name of the collection.
        """
        settings = get_settings()
        self.persist_directory = persist_directory or settings.persist_directory
        self.collection_name = collection_name
        self.embeddings = embeddings

        # Ensure the persist directory exists
        self.persist_directory = Path(self.persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)

        logger.info(f"Initializing vector store at: {self.persist_directory}")

        self._vectorstore: Optional[Chroma] = None
        self._initialize()

    def _initialize(self) -> None:
        """Initialize the Chroma vector store."""
        self._vectorstore = Chroma(
            embedding_function=self.embeddings,
            persist_directory=str(self.persist_directory),
            collection_name=self.collection_name,
        )

        # Get collection info
        collection = self._vectorstore._collection
        count = collection.count()
        logger.info(f"Vector store initialized with {count} document(s)")

    @property
    def vectorstore(self) -> Chroma:
        """Get the underlying Chroma vector store."""
        if self._vectorstore is None:
            self._initialize()
        return self._vectorstore

    def add_documents(
        self,
        documents: List[Document],
        ids: Optional[List[str]] = None,
    ) -> List[str]:
        """Add documents to the vector store.

        Args:
            documents: List of documents to add.
            ids: Optional list of IDs for the documents.

        Returns:
            List of document IDs.
        """
        if not documents:
            logger.warning("No documents provided to add")
            return []

        logger.info(f"Adding {len(documents)} document(s) to vector store")

        # Extract text content and metadata
        texts = [doc.page_content for doc in documents]
        metadatas = [doc.metadata for doc in documents]

        # Add documents
        document_ids = self.vectorstore.add_texts(
            texts=texts,
            metadatas=metadatas,
            ids=ids,
        )

        logger.info(f"Added {len(document_ids)} document(s)")
        return document_ids

    def similarity_search(
        self,
        query: str,
        k: int = 4,
        filter: Optional[dict] = None,
    ) -> List[Document]:
        """Perform similarity search on the vector store.

        Args:
            query: The query string to search for.
            k: Number of results to return.
            filter: Optional metadata filter.

        Returns:
            List of most similar documents.
        """
        logger.debug(f"Searching for: {query[:50]}...")

        docs = self.vectorstore.similarity_search(
            query=query,
            k=k,
            filter=filter,
        )

        logger.debug(f"Found {len(docs)} document(s)")
        return docs

    def similarity_search_with_score(
        self,
        query: str,
        k: int = 4,
        filter: Optional[dict] = None,
    ) -> List[Tuple[Document, float]]:
        """Perform similarity search with scores.

        Args:
            query: The query string to search for.
            k: Number of results to return.
            filter: Optional metadata filter.

        Returns:
            List of tuples containing (document, score).
        """
        logger.debug(f"Searching with score for: {query[:50]}...")

        docs = self.vectorstore.similarity_search_with_score(
            query=query,
            k=k,
            filter=filter,
        )

        logger.debug(f"Found {len(docs)} document(s)")
        return docs

    def max_marginal_relevance_search(
        self,
        query: str,
        k: int = 4,
        fetch_k: int = 20,
        filter: Optional[dict] = None,
    ) -> List[Document]:
        """Perform maximum marginal relevance search.

        This is useful for getting diverse results.

        Args:
            query: The query string to search for.
            k: Number of results to return.
            fetch_k: Number of documents to fetch before filtering.
            filter: Optional metadata filter.

        Returns:
            List of diverse, relevant documents.
        """
        logger.debug(f"MMR search for: {query[:50]}...")

        docs = self.vectorstore.max_marginal_relevance_search(
            query=query,
            k=k,
            fetch_k=fetch_k,
            filter=filter,
        )

        logger.debug(f"Found {len(docs)} document(s)")
        return docs

    def delete_collection(self) -> None:
        """Delete the entire collection."""
        logger.warning("Deleting vector store collection")
        self._vectorstore.delete_collection()
        self._vectorstore = None
        logger.info("Collection deleted")

    def get_document_count(self) -> int:
        """Get the number of documents in the vector store.

        Returns:
            Number of documents.
        """
        return self.vectorstore._collection.count()

    def clear(self) -> None:
        """Clear all documents from the vector store."""
        logger.warning("Clearing all documents from vector store")
        self.delete_collection()
        self._initialize()
        logger.info("Vector store cleared")


def create_vector_store(
    embeddings: Embeddings,
    documents: Optional[List[Document]] = None,
    persist_directory: Optional[Path] = None,
    collection_name: str = "rag_documents",
) -> VectorStore:
    """Create and optionally populate a vector store.

    Args:
        embeddings: An embeddings model to use.
        documents: Optional list of documents to add.
        persist_directory: Directory to persist the vector store.
        collection_name: Name of the collection.

    Returns:
        A populated VectorStore instance.
    """
    vector_store = VectorStore(
        embeddings=embeddings,
        persist_directory=persist_directory,
        collection_name=collection_name,
    )

    if documents:
        vector_store.add_documents(documents)

    return vector_store
