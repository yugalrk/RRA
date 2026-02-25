"""RAG pipeline module for the RAG application.

This module provides the core RAG functionality that combines:
- Document loading
- Text chunking
- Embeddings generation
- Vector store retrieval
- LLM question answering using Ollama
"""

from pathlib import Path
from typing import List, Optional, Union

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_ollama import ChatOllama

from rag.config import get_settings
from rag.embeddings import get_embeddings_model, get_ollama_embeddings
from rag.loaders import DocumentLoader
from rag.logging_ import get_logger
from rag.text_splitter import TextChunker
from rag.vectorstore import VectorStore, create_vector_store

logger = get_logger(__name__)


class RAGPipeline:
    """A complete RAG pipeline for question answering over documents."""

    def __init__(
        self,
        documents_dir: Optional[Path] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        top_k: Optional[int] = None,
    ):
        """Initialize the RAG pipeline.

        Args:
            documents_dir: Directory containing documents.
            chunk_size: Maximum size of text chunks.
            chunk_overlap: Overlap between chunks.
            top_k: Number of documents to retrieve.
        """
        settings = get_settings()

        self.documents_dir = documents_dir or settings.documents_dir
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
        self.top_k = top_k or settings.top_k

        # Components (initialized lazily)
        self._loader: Optional[DocumentLoader] = None
        self._chunker: Optional[TextChunker] = None
        self._embeddings: Optional[object] = None
        self._vector_store: Optional[VectorStore] = None
        self._llm: Optional[ChatOllama] = None
        self._chain: Optional[object] = None

        # Track if documents are loaded
        self._documents_loaded = False

    @property
    def loader(self) -> DocumentLoader:
        """Get the document loader."""
        if self._loader is None:
            self._loader = DocumentLoader(self.documents_dir)
        return self._loader

    @property
    def chunker(self) -> TextChunker:
        """Get the text chunker."""
        if self._chunker is None:
            self._chunker = TextChunker(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )
        return self._chunker

    @property
    def embeddings(self):
        """Get the embeddings model."""
        if self._embeddings is None:
            self._embeddings = get_ollama_embeddings()
        return self._embeddings

    @property
    def vector_store(self) -> VectorStore:
        """Get the vector store."""
        if self._vector_store is None:
            self._vector_store = VectorStore(
                embeddings=self.embeddings,
            )
        return self._vector_store

    @property
    def llm(self) -> ChatOllama:
        """Get the LLM model."""
        if self._llm is None:
            settings = get_settings()
            self._llm = ChatOllama(
                base_url=settings.ollama_base_url,
                model=settings.ollama_model,
                temperature=settings.ollama_temperature,
                num_ctx=settings.ollama_num_ctx,
            )
            logger.info(f"LLM initialized: {settings.ollama_model}")
        return self._llm

    def load_documents(
        self,
        directory: Optional[Path] = None,
        rebuild: bool = False,
    ) -> int:
        """Load documents from a directory and create the vector store.

        Args:
            directory: Directory containing documents.
            rebuild: Whether to rebuild the vector store.

        Returns:
            Number of documents loaded.
        """
        directory = directory or self.documents_dir
        logger.info(f"Loading documents from: {directory}")

        # Use the new load_and_chunk method for better processing
        chunks = self.loader.load_and_chunk(
            directory=directory,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

        if not chunks:
            logger.warning("No documents found to process")
            return 0

        logger.info(f"Created {len(chunks)} chunks from documents")

        # Create or update vector store
        if rebuild or self._vector_store is None:
            self._vector_store = create_vector_store(
                embeddings=self.embeddings,
                documents=chunks,
            )
        else:
            self._vector_store.add_documents(chunks)

        self._documents_loaded = True
        logger.info("Documents loaded and indexed successfully")

        return len(chunks)

    def load_arxiv(
        self,
        arxiv_id: str,
        rebuild: bool = False,
    ) -> int:
        """Load an arXiv paper by ID and add to vector store.
        
        Args:
            arxiv_id: The arXiv ID (e.g., "2601.20802")
            rebuild: Whether to rebuild the vector store.
            
        Returns:
            Number of chunks created.
        """
        logger.info(f"Loading arXiv paper: {arxiv_id}")
        
        # Load and chunk the arXiv paper
        chunks = self.loader.load_arxiv_and_chunk(
            arxiv_id=arxiv_id,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        
        if not chunks:
            logger.warning(f"No content found for arXiv:{arxiv_id}")
            return 0
        
        logger.info(f"Created {len(chunks)} chunks from arXiv:{arxiv_id}")
        
        # Create or update vector store
        if rebuild or self._vector_store is None:
            self._vector_store = create_vector_store(
                embeddings=self.embeddings,
                documents=chunks,
            )
        else:
            self._vector_store.add_documents(chunks)
        
        self._documents_loaded = True
        logger.info(f"arXiv paper {arxiv_id} loaded and indexed successfully")
        
        return len(chunks)

    def retrieve(
        self,
        query: str,
        k: Optional[int] = None,
        use_hybrid: bool = True,
        alpha: Optional[float] = None,
    ) -> List[Document]:
        """Retrieve relevant documents for a query.

        Args:
            query: The search query.
            k: Number of documents to retrieve.
            use_hybrid: Whether to use hybrid search (default: True).
            alpha: Weight for hybrid search (0=keyword only, 1=semantic only, default: 0.5).
                   Only used if use_hybrid is True.

        Returns:
            List of relevant documents.
        """
        k = k or self.top_k

        if not self._documents_loaded:
            logger.warning("No documents loaded, loading now...")
            self.load_documents()

        if use_hybrid:
            return self.vector_store.hybrid_search(query, k=k, alpha=alpha)
        else:
            return self.vector_store.similarity_search(query, k=k)

    def generate_answer(
        self,
        query: str,
        retrieve_k: Optional[int] = None,
        return_context: bool = False,
        use_hybrid: bool = True,
        alpha: Optional[float] = None,
    ) -> Union[str, tuple[str, List[Document]]]:
        """Generate an answer to a question using RAG.

        Args:
            query: The user's question.
            retrieve_k: Number of documents to retrieve.
            return_context: Whether to return the retrieved documents.
            use_hybrid: Whether to use hybrid search (default: True).
            alpha: Weight for hybrid search (0=keyword only, 1=semantic only, default: 0.5).
                   Only used if use_hybrid is True.

        Returns:
            The generated answer, or tuple of (answer, documents) if return_context=True.
        """
        logger.info(f"Processing query: {query[:50]}...")

        # Retrieve relevant documents
        docs = self.retrieve(query, k=retrieve_k or self.top_k, use_hybrid=use_hybrid, alpha=alpha)

        if not docs:
            logger.warning("No relevant documents found")
            return "I couldn't find any relevant documents to answer your question.", [] if return_context else "I couldn't find any relevant documents to answer your question."

        # Build context from documents
        context = "\n\n".join([doc.page_content for doc in docs])

        # Create prompt template
        template = """You are a helpful AI assistant. Use the following context from documents to answer the user's question.

Context:
{context}

Question: {question}

Instructions:
- Provide a clear and accurate answer based only on the context provided
- If the answer cannot be determined from the context, say so
- Keep your answer concise but informative
- If relevant, cite the source documents

Answer:"""

        prompt = ChatPromptTemplate.from_template(template)

        # Create the chain
        chain = (
            {"context": lambda x: context, "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )

        # Generate answer
        answer = chain.invoke(query)

        logger.info("Answer generated successfully")

        if return_context:
            return answer, docs

        return answer

    async def agenerate_answer(
        self,
        query: str,
        retrieve_k: Optional[int] = None,
        return_context: bool = False,
    ) -> Union[str, tuple[str, List[Document]]]:
        """Async version of generate_answer.

        Args:
            query: The user's question.
            retrieve_k: Number of documents to retrieve.
            return_context: Whether to return the retrieved documents.

        Returns:
            The generated answer, or tuple of (answer, documents) if return_context=True.
        """
        return self.generate_answer(query, retrieve_k, return_context)

    def get_document_count(self) -> int:
        """Get the number of documents in the vector store.

        Returns:
            Number of documents.
        """
        if self._vector_store is None:
            return 0
        return self.vector_store.get_document_count()

    def clear_vector_store(self) -> None:
        """Clear all documents from the vector store."""
        if self._vector_store:
            self._vector_store.clear()
            self._documents_loaded = False
            logger.info("Vector store cleared")

    def summarize_chunk(self, chunk_text: str) -> str:
        """Generate a summary for a chunk of text.

        Args:
            chunk_text: The text chunk to summarize.

        Returns:
            A summary of the text.
        """
        template = """Summarize the following text in 2-3 sentences:

{text}

Summary:"""

        prompt = ChatPromptTemplate.from_template(template)
        chain = prompt | self.llm | StrOutputParser()
        return chain.invoke({"text": chunk_text})

    def extract_key_points(self, chunk_text: str) -> List[str]:
        """Extract key points from a chunk of text.

        Args:
            chunk_text: The text chunk to analyze.

        Returns:
            List of key points.
        """
        template = """Extract 3-5 key points from the following text. Return as a bulleted list:

{text}

Key Points:"""

        prompt = ChatPromptTemplate.from_template(template)
        chain = prompt | self.llm | StrOutputParser()
        result = chain.invoke({"text": chunk_text})
        # Parse the bullet points
        points = [line.strip("- ").strip() for line in result.split("\n") if line.strip()]
        return points

    def generate_questions(self, chunk_text: str, num_questions: int = 3) -> List[str]:
        """Generate search-friendly questions for a chunk of text.

        Args:
            chunk_text: The text chunk to generate questions for.
            num_questions: Number of questions to generate.

        Returns:
            List of generated questions.
        """
        template = f"""Generate {num_questions} search-friendly questions that this text could answer. 
Return as a numbered list:

{text}

Questions:"""

        prompt = ChatPromptTemplate.from_template(template)
        chain = prompt | self.llm | StrOutputParser()
        result = chain.invoke({"text": chunk_text})
        # Parse the questions
        questions = []
        for line in result.split("\n"):
            line = line.strip()
            if line:
                # Remove numbering like "1." or "1)"
                question = line.lstrip("0123456789.) ").strip()
                if question and "?" in question:
                    questions.append(question)
        return questions[:num_questions]

    def process_documents_with_metadata(
        self,
        directory: Optional[Path] = None,
        rebuild: bool = False,
    ) -> List[dict]:
        """Process documents and generate summaries, key points, and questions.

        Args:
            directory: Directory containing documents.
            rebuild: Whether to rebuild the vector store.

        Returns:
            List of processed chunks with metadata.
        """
        directory = directory or self.documents_dir
        logger.info(f"Processing documents with metadata from: {directory}")

        # Load documents
        documents = self.loader.load_directory(directory)

        if not documents:
            logger.warning("No documents found to process")
            return []

        # Split into chunks
        chunks = self.chunker.split_documents(documents)
        logger.info(f"Created {len(chunks)} chunks, processing with metadata...")

        processed_chunks = []
        for i, chunk in enumerate(chunks):
            logger.info(f"Processing chunk {i+1}/{len(chunks)}")

            try:
                # Generate metadata
                summary = self.summarize_chunk(chunk.page_content)
                key_points = self.extract_key_points(chunk.page_content)
                questions = self.generate_questions(chunk.page_content)

                processed_chunk = {
                    "chunk_id": i,
                    "content": chunk.page_content,
                    "summary": summary,
                    "key_points": key_points,
                    "questions": questions,
                    "source": chunk.metadata.get("source", "unknown"),
                    "file_name": chunk.metadata.get("file_name", "unknown"),
                }
                processed_chunks.append(processed_chunk)

            except Exception as e:
                logger.error(f"Error processing chunk {i}: {e}")
                # Add chunk without metadata on error
                processed_chunks.append({
                    "chunk_id": i,
                    "content": chunk.page_content,
                    "summary": "Error generating summary",
                    "key_points": [],
                    "questions": [],
                    "source": chunk.metadata.get("source", "unknown"),
                    "file_name": chunk.metadata.get("file_name", "unknown"),
                })

        # Add to vector store
        if rebuild or self._vector_store is None:
            self._vector_store = create_vector_store(
                embeddings=self.embeddings,
                documents=chunks,
            )
        else:
            self._vector_store.add_documents(chunks)

        self._documents_loaded = True
        logger.info(f"Processed {len(processed_chunks)} chunks with metadata")

        return processed_chunks


def create_rag_pipeline(
    documents_dir: Optional[Path] = None,
    auto_load: bool = True,
) -> RAGPipeline:
    """Create a RAG pipeline.

    Args:
        documents_dir: Directory containing documents.
        auto_load: Whether to automatically load documents.

    Returns:
        A RAGPipeline instance.
    """
    pipeline = RAGPipeline(documents_dir=documents_dir)

    if auto_load:
        pipeline.load_documents()

    return pipeline
