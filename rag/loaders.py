"""Document loaders for the RAG application.

This module provides various document loaders to handle different file formats.
It supports: TXT, Markdown, PDF, DOCX, HTML, and ArXiv papers.
"""

from pathlib import Path
from typing import Iterator, List, Optional, Union

from langchain_core.documents import Document
from langchain_community.document_loaders import (
    TextLoader,
    UnstructuredMarkdownLoader,
    PyMuPDFLoader,
    UnstructuredWordDocumentLoader,
    UnstructuredHTMLLoader,
    ArxivLoader,
    PDFMinerLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.config import get_settings
from rag.logging_ import get_logger

logger = get_logger(__name__)


class DocumentLoader:
    """A unified document loader that handles multiple file formats."""

    def __init__(self, documents_dir: Optional[Path] = None):
        """Initialize the document loader.

        Args:
            documents_dir: Directory containing documents to load.
                          Defaults to settings.documents_dir.
        """
        settings = get_settings()
        self.documents_dir = documents_dir or settings.documents_dir
        self.supported_extensions = settings.supported_extensions
        
        # Default text splitter for general documents
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
        )

    def _get_loader_for_file(self, file_path: Path) -> Optional[object]:
        """Get the appropriate loader for a file based on its extension.

        Args:
            file_path: Path to the file.

        Returns:
            A LangChain document loader instance, or None if unsupported.
        """
        extension = file_path.suffix.lower()

        # For PDFs, we use PyMuPDFLoader (best for ArXiv papers)
        # For local files, we don't use ArxivLoader (it's for online arXiv)
        loaders = {
            ".txt": TextLoader,
            ".md": UnstructuredMarkdownLoader,
            ".markdown": UnstructuredMarkdownLoader,
            ".pdf": PyMuPDFLoader,  # Best for local PDFs including ArXiv
            ".docx": UnstructuredWordDocumentLoader,
            ".doc": UnstructuredWordDocumentLoader,
            ".html": UnstructuredHTMLLoader,
            ".htm": UnstructuredHTMLLoader,
        }

        loader_class = loaders.get(extension)
        if loader_class is None:
            logger.warning(f"Unsupported file type: {extension}")
            return None

        # These loaders don't support encoding parameter
        if extension == ".pdf":
            return loader_class(str(file_path))
        
        return loader_class(str(file_path), encoding="utf-8")

    def load_file(self, file_path: Union[str, Path]) -> List[Document]:
        """Load a single document from a file.

        Args:
            file_path: Path to the file to load.

        Returns:
            List of Document objects.

        Raises:
            FileNotFoundError: If the file doesn't exist.
            ValueError: If the file type is not supported.
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        loader = self._get_loader_for_file(file_path)
        if loader is None:
            raise ValueError(f"Unsupported file type: {file_path.suffix}")

        try:
            logger.info(f"Loading document: {file_path.name}")
            documents = loader.load()
            
            # Add source metadata to each document
            for doc in documents:
                doc.metadata["source"] = str(file_path)
                doc.metadata["file_name"] = file_path.name
            
            logger.info(f"Loaded {len(documents)} document(s) from {file_path.name}")
            return documents
        except Exception as e:
            logger.error(f"Error loading {file_path.name}: {e}")
            # Try fallback loader for PDFs
            if file_path.suffix.lower() == ".pdf":
                logger.info(f"Trying fallback loader for {file_path.name}")
                return self._load_pdf_fallback(file_path)
            raise

    def _load_pdf_fallback(self, file_path: Path) -> List[Document]:
        """Fallback PDF loader using PDFMinerLoader.
        
        Args:
            file_path: Path to the PDF file.
            
        Returns:
            List of Document objects.
        """
        try:
            loader = PDFMinerLoader(str(file_path))
            documents = loader.load()
            
            for doc in documents:
                doc.metadata["source"] = str(file_path)
                doc.metadata["file_name"] = file_path.name
            
            logger.info(f"Loaded {len(documents)} document(s) from {file_path.name} (fallback)")
            return documents
        except Exception as e:
            logger.error(f"Fallback loader also failed for {file_path.name}: {e}")
            raise

    def load_and_chunk(
        self, 
        file_path: Optional[Union[str, Path]] = None,
        directory: Optional[Path] = None,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> List[Document]:
        """Load documents and split them into chunks.
        
        Args:
            file_path: Path to a single file to load.
            directory: Directory to load documents from.
            chunk_size: Maximum size of text chunks.
            chunk_overlap: Overlap between chunks.
            
        Returns:
            List of chunked Document objects.
        """
        documents = []
        
        if file_path:
            documents = self.load_file(file_path)
        elif directory:
            documents = self.load_directory(directory)
        else:
            documents = self.load_directory(self.documents_dir)
        
        if not documents:
            return []
        
        # Split into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
        )
        
        chunks = splitter.split_documents(documents)
        logger.info(f"Created {len(chunks)} chunks from {len(documents)} documents")
        
        return chunks

    def load_arxiv_paper(self, arxiv_id: str) -> List[Document]:
        """Load an arXiv paper by ID.
        
        Args:
            arxiv_id: The arXiv ID (e.g., "2601.20802" or "cond-mat/0405069")
            
        Returns:
            List of Document objects from the arXiv paper.
        """
        logger.info(f"Loading arXiv paper: {arxiv_id}")
        
        try:
            loader = ArxivLoader(query=arxiv_id, load_all_available_meta=True)
            documents = loader.load()
            
            for doc in documents:
                doc.metadata["source"] = f"arxiv:{arxiv_id}"
                doc.metadata["file_name"] = f"{arxiv_id}.pdf"
            
            logger.info(f"Loaded {len(documents)} document(s) from arXiv:{arxiv_id}")
            return documents
        except Exception as e:
            logger.error(f"Error loading arXiv paper {arxiv_id}: {e}")
            raise

    def load_arxiv_and_chunk(
        self,
        arxiv_id: str,
        chunk_size: int = 1200,
        chunk_overlap: int = 100,
    ) -> List[Document]:
        """Load an arXiv paper and split into chunks.
        
        Args:
            arxiv_id: The arXiv ID.
            chunk_size: Maximum size of text chunks.
            chunk_overlap: Overlap between chunks.
            
        Returns:
            List of chunked Document objects.
        """
        documents = self.load_arxiv_paper(arxiv_id)
        
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
        )
        
        chunks = splitter.split_documents(documents)
        logger.info(f"Created {len(chunks)} chunks from arXiv:{arxiv_id}")
        
        return chunks

    def load_directory(
        self,
        directory: Optional[Path] = None,
        recursive: bool = False,
    ) -> List[Document]:
        """Load all supported documents from a directory.

        Args:
            directory: Directory to load documents from.
                      Defaults to self.documents_dir.
            recursive: Whether to search subdirectories recursively.

        Returns:
            List of all loaded Document objects.
        """
        directory = directory or self.documents_dir
        directory = Path(directory)

        if not directory.exists():
            raise NotADirectoryError(f"Directory not found: {directory}")

        logger.info(f"Loading documents from: {directory}")

        all_documents = []

        # Find all supported files
        if recursive:
            pattern = "**/*"
        else:
            pattern = "*"

        files = []
        for ext in self.supported_extensions:
            files.extend(directory.glob(f"{pattern}{ext}"))

        logger.info(f"Found {len(files)} supported file(s)")

        for file_path in files:
            try:
                documents = self.load_file(file_path)
                all_documents.extend(documents)
            except Exception as e:
                logger.error(f"Failed to load {file_path}: {e}")
                continue

        logger.info(f"Loaded {len(all_documents)} total document(s)")
        return all_documents

    def iter_files(self, directory: Optional[Path] = None) -> Iterator[Path]:
        """Iterate over supported files in a directory.

        Args:
            directory: Directory to search.
                      Defaults to self.documents_dir.

        Yields:
            Path objects for each supported file.
        """
        directory = directory or self.documents_dir
        directory = Path(directory)

        for ext in self.supported_extensions:
            yield from directory.glob(f"*{ext}")
            yield from directory.glob(f"**/*{ext}")
