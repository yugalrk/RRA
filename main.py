"""Main entry point for the RAG application."""

from rag.main import app

if __name__ == "__main__":
    import subprocess
    import sys
    
    # Use uv run to ensure we're using the correct virtual environment with rank-bm25
    subprocess.run(
        [
            "uv", "run", "--with", "rank-bm25", "uvicorn", "rag.main:app",
            "--host", "0.0.0.0",
            "--port", "8000"
        ]
    )
