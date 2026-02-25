"""Vector store module for the RAG application.

This module provides vector store functionality using ChromaDB
to store and retrieve document embeddings, with support for hybrid
search combining semantic and keyword-based retrieval.
"""

from pathlib import Path
from typing import List, Optional, Tuple

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_chroma import Chroma
from rank_bm25 import BM25Okapi

from rag.config import get_settings
from rag.logging_ import get_logger

logger = get_logger(__name__)


class VectorStore:
    """A vector store for storing and retrieving document embeddings
    with support for hybrid search (semantic + keyword-based).
    """

    def __init__(
        self,
        embeddings: Embeddings,
        persist_directory: Optional[Path] = None,
        collection_name: str = "rag_documents",
        alpha: float = 0.5,
    ):
        """Initialize the vector store.

        Args:
            embeddings: An embeddings model to use.
            persist_directory: Directory to persist the vector store.
            collection_name: Name of the collection.
            alpha: Weight for hybrid search (0=keyword only, 1=semantic only, default=0.5 balanced)
        """
        settings = get_settings()
        self.persist_directory = persist_directory or settings.persist_directory
        self.collection_name = collection_name
        self.embeddings = embeddings
        self.alpha = alpha

        # Ensure the persist directory exists
        self.persist_directory = Path(self.persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)

        logger.info(f"Initializing vector store at: {self.persist_directory}")

        self._vectorstore: Optional[Chroma] = None
        self._bm25: Optional[BM25Okapi] = None
        self._doc_cache: List[Document] = []
        self._doc_ids: List[str] = []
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

        # Initialize BM25 index if documents exist
        if count > 0:
            self._initialize_bm25()

    def _initialize_bm25(self) -> None:
        """Initialize BM25 index from existing documents in the vector store."""
        try:
            # Get all documents from the vector store
            results = self._vectorstore.get()
            if results and results.get("documents"):
                documents = results["documents"]
                metadatas = results.get("metadatas", [{}] * len(documents))
                ids = results.get("ids", [str(i) for i in range(len(documents))])

                # Create Document objects
                self._doc_cache = [
                    Document(page_content=doc, metadata=meta)
                    for doc, meta in zip(documents, metadatas)
                ]
                self._doc_ids = ids

                # Tokenize documents for BM25
                tokenized_docs = [doc.page_content.lower().split() for doc in self._doc_cache]
                self._bm25 = BM25Okapi(tokenized_docs)
                logger.info(f"BM25 index initialized with {len(self._doc_cache)} documents")
        except Exception as e:
            logger.warning(f"Could not initialize BM25 index: {e}")
            self._bm25 = None

    def _tokenize(self, text: str) -> List[str]:
        """Tokenize text for BM25 search."""
        return text.lower().split()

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

        # Rebuild BM25 index with new documents
        self._initialize_bm25()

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

    def hybrid_search(
        self,
        query: str,
        k: int = 4,
        alpha: Optional[float] = None,
        filter: Optional[dict] = None,
    ) -> List[Document]:
        """Perform hybrid search combining semantic and keyword-based retrieval.

        This method combines:
        - Semantic similarity search (embedding-based)
        - BM25 keyword search

        The results are merged using a weighted score where:
        - alpha=0: keyword-only (BM25)
        - alpha=1: semantic-only (embeddings)
        - alpha=0.5: balanced (default)

        Args:
            query: The query string to search for.
            k: Number of results to return.
            alpha: Weight for hybrid search (overrides instance alpha if provided).
                   0=keyword only, 1=semantic only, default=0.5 balanced.
            filter: Optional metadata filter.

        Returns:
            List of most relevant documents combining both methods.
        """
        alpha = alpha if alpha is not None else self.alpha
        logger.info(f"Performing hybrid search for: {query[:50]}... (alpha={alpha})")

        fetch_k = k * 3  # Fetch more documents for better hybrid merging

        # 1. Semantic search (embeddings)
        semantic_docs = self.vectorstore.similarity_search(
            query=query,
            k=fetch_k,
            filter=filter,
        )

        # 2. Keyword search (BM25)
        keyword_docs = []
        if self._bm25 is not None and self._doc_cache:
            try:
                tokenized_query = self._tokenize(query)
                bm25_scores = self._bm25.get_scores(tokenized_query)
                
                # Get top-k indices
                top_indices = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:fetch_k]
                
                keyword_docs = [self._doc_cache[i] for i in top_indices if bm25_scores[i] > 0]
                logger.debug(f"BM25 found {len(keyword_docs)} documents")
            except Exception as e:
                logger.warning(f"BM25 search failed: {e}")
                keyword_docs = []

        # 3. Combine results using weighted scoring
        combined_docs = self._merge_results(
            semantic_docs, 
            keyword_docs, 
            k=k, 
            alpha=alpha
        )

        logger.info(f"Hybrid search returned {len(combined_docs)} documents")
        return combined_docs

    def _merge_results(
        self,
        semantic_docs: List[Document],
        keyword_docs: List[Document],
        k: int,
        alpha: float,
    ) -> List[Document]:
        """Merge results from semantic and keyword search using weighted scoring.

        Args:
            semantic_docs: Documents from semantic search.
            keyword_docs: Documents from keyword (BM25) search.
            k: Number of results to return.
            alpha: Weight for semantic search (1-alpha for keyword).

        Returns:
            Merged and ranked list of documents.
        """
        # Create a map of documents by content (to detect duplicates)
        doc_scores: dict[str, tuple[Document, float]] = {}

        # Normalize semantic scores (assume cosine similarity 0-1)
        if semantic_docs:
            for i, doc in enumerate(semantic_docs):
                # Higher rank = higher score
                score = 1.0 - (i / len(semantic_docs)) if semantic_docs else 0
                key = doc.page_content[:100]  # Use first 100 chars as key
                
                if key not in doc_scores:
                    doc_scores[key] = (doc, 0.0)
                
                existing_doc, existing_score = doc_scores[key]
                doc_scores[key] = (existing_doc, existing_score + (alpha * score))

        # Normalize BM25 scores
        if keyword_docs:
            # BM25 scores can be negative, so normalize to 0-1 range
            max_score = 1.0
            for i, doc in enumerate(keyword_docs):
                # BM25 typically gives higher scores for more relevant docs
                score = 1.0 - (i / len(keyword_docs)) if keyword_docs else 0
                key = doc.page_content[:100]
                
                if key not in doc_scores:
                    doc_scores[key] = (doc, 0.0)
                
                existing_doc, existing_score = doc_scores[key]
                doc_scores[key] = (existing_doc, existing_score + ((1 - alpha) * score))

        # Sort by combined score and return top-k
        ranked = sorted(doc_scores.values(), key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in ranked[:k]]

    def set_alpha(self, alpha: float) -> None:
        """Set the alpha weight for hybrid search.

        Args:
            alpha: Weight for semantic search (0=keyword only, 1=semantic only)
        """
        if not 0 <= alpha <= 1:
            raise ValueError("Alpha must be between 0 and 1")
        self.alpha = alpha
        logger.info(f"Hybrid search alpha set to {alpha}")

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
    alpha: float = 0.5,
) -> VectorStore:
    """Create and optionally populate a vector store.

    Args:
        embeddings: An embeddings model to use.
        documents: Optional list of documents to add.
        persist_directory: Directory to persist the vector store.
        collection_name: Name of the collection.
        alpha: Weight for hybrid search (0=keyword only, 1=semantic only, default=0.5 balanced)

    Returns:
        A populated VectorStore instance.
    """
    vector_store = VectorStore(
        embeddings=embeddings,
        persist_directory=persist_directory,
        collection_name=collection_name,
        alpha=alpha,
    )

    if documents:
        vector_store.add_documents(documents)

    return vector_store
