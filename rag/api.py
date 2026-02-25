"""FastAPI endpoints for the RAG application."""

from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from rag.config import get_settings
from rag.logging_ import get_logger
from rag.pipeline import RAGPipeline

logger = get_logger(__name__)

# Create router
router = APIRouter(prefix="/api/v1", tags=["RAG"])

# Global pipeline instance
_pipeline: Optional[RAGPipeline] = None


def get_pipeline() -> RAGPipeline:
    """Get or create the global RAG pipeline."""
    global _pipeline
    if _pipeline is None:
        _pipeline = RAGPipeline()
    return _pipeline


# Request/Response models
class QueryRequest(BaseModel):
    """Request model for query endpoint."""

    query: str = Field(..., description="The user's question")
    top_k: Optional[int] = Field(None, description="Number of documents to retrieve")
    return_context: bool = Field(
        False, description="Whether to return the retrieved documents"
    )


class QueryResponse(BaseModel):
    """Response model for query endpoint."""

    answer: str
    sources: Optional[List[dict]] = None


class DocumentInfo(BaseModel):
    """Information about a document in the system."""

    file_name: str
    source: str


class StatusResponse(BaseModel):
    """Response model for status endpoint."""

    status: str
    document_count: int
    documents: List[DocumentInfo]


class LoadDocumentsRequest(BaseModel):
    """Request model for loading documents."""

    directory: Optional[str] = Field(None, description="Directory to load documents from")
    rebuild: bool = Field(False, description="Whether to rebuild the vector store")


class LoadDocumentsResponse(BaseModel):
    """Response model for document loading."""

    status: str
    chunks_created: int


# Endpoints
@router.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest) -> QueryResponse:
    """Ask a question and get an answer from the RAG system.

    Args:
        request: The query request containing the question and options.

    Returns:
        The generated answer and optionally the source documents.
    """
    try:
        pipeline = get_pipeline()

        # Load documents if not already loaded
        if not pipeline._documents_loaded:
            pipeline.load_documents()

        # Generate answer
        if request.return_context:
            answer, docs = pipeline.generate_answer(
                query=request.query,
                retrieve_k=request.top_k,
                return_context=True,
            )

            # Format sources
            sources = []
            for doc in docs:
                sources.append(
                    {
                        "content": doc.page_content[:500] + "..."
                        if len(doc.page_content) > 500
                        else doc.page_content,
                        "source": doc.metadata.get("source", "unknown"),
                        "file_name": doc.metadata.get("file_name", "unknown"),
                    }
                )

            return QueryResponse(answer=answer, sources=sources)
        else:
            answer = pipeline.generate_answer(
                query=request.query,
                retrieve_k=request.top_k,
                return_context=False,
            )

            return QueryResponse(answer=answer)

    except Exception as e:
        logger.error(f"Error processing query: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/status", response_model=StatusResponse)
async def status() -> StatusResponse:
    """Get the status of the RAG system.

    Returns:
        Information about loaded documents and the system state.
    """
    try:
        pipeline = get_pipeline()

        # Get document count
        count = pipeline.get_document_count()

        # Get documents info if available
        documents = []
        if pipeline._vector_store is not None:
            # This is a simplified approach - in production you'd want to track this better
            docs = pipeline.vector_store.similarity_search(" ", k=count)
            for doc in docs:
                documents.append(
                    DocumentInfo(
                        file_name=doc.metadata.get("file_name", "unknown"),
                        source=doc.metadata.get("source", "unknown"),
                    )
                )

        return StatusResponse(
            status="ready" if count > 0 else "no_documents",
            document_count=count,
            documents=documents,
        )

    except Exception as e:
        logger.error(f"Error getting status: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/documents/load", response_model=LoadDocumentsResponse)
async def load_documents(request: LoadDocumentsRequest) -> LoadDocumentsResponse:
    """Load documents from a directory.

    Args:
        request: The load request containing the directory path and options.

    Returns:
        Status of the document loading operation.
    """
    try:
        pipeline = get_pipeline()

        directory = Path(request.directory) if request.directory else None
        chunks = pipeline.load_documents(directory=directory, rebuild=request.rebuild)

        return LoadDocumentsResponse(
            status="success",
            chunks_created=chunks,
        )

    except Exception as e:
        logger.error(f"Error loading documents: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)) -> dict:
    """Upload a single document to the RAG system.

    Args:
        file: The uploaded file.

    Returns:
        Status of the upload operation.
    """
    try:
        # Save the uploaded file
        settings = get_settings()
        upload_dir = settings.documents_dir / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)

        file_path = upload_dir / file.filename
        content = await file.read()

        with open(file_path, "wb") as f:
            f.write(content)

        # Reload documents
        pipeline = get_pipeline()
        pipeline.load_documents(rebuild=False)

        return {
            "status": "success",
            "filename": file.filename,
            "path": str(file_path),
        }

    except Exception as e:
        logger.error(f"Error uploading document: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/documents/clear")
async def clear_documents() -> dict:
    """Clear all documents from the vector store.

    Returns:
        Status of the clear operation.
    """
    try:
        pipeline = get_pipeline()
        pipeline.clear_vector_store()

        return {"status": "success", "message": "All documents cleared"}

    except Exception as e:
        logger.error(f"Error clearing documents: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/documents/rebuild")
async def rebuild_index() -> dict:
    """Rebuild the entire vector store index.

    Returns:
        Status of the rebuild operation.
    """
    try:
        pipeline = get_pipeline()
        chunks = pipeline.load_documents(rebuild=True)

        return {
            "status": "success",
            "chunks_created": chunks,
            "message": "Vector store rebuilt",
        }

    except Exception as e:
        logger.error(f"Error rebuilding index: {e}")
        raise HTTPException(status_code=500, detail=str(e))
