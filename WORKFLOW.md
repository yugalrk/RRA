# RAG Application Workflow & Implementation Guide

## Overview

This document provides a comprehensive overview of the RAG (Retrieval Augmented Generation) application - from concept to deployment.

---

## 1. Project Architecture

### High-Level Flow

```
User Query → API/UI → RAG Pipeline → Document Retrieval → LLM Response
                ↓
         [Hybrid Search]
         ↓           ↓
    Semantic     Keyword
    (Embeddings) (BM25)
         ↓           ↓
         └─────┬─────┘
               ↓
         Combined Results
```

### Components

1. **Document Loaders** (`rag/loaders.py`)
   - Supports multiple formats: PDF, TXT, Markdown, DOCX, HTML
   - ArXiv paper loading capability

2. **Text Chunker** (`rag/text_splitter.py`)
   - Splits documents into manageable chunks
   - Configurable chunk size and overlap

3. **Embeddings** (`rag/embeddings.py`)
   - Uses Ollama's `nomic-embed-text` for semantic embeddings
   - Alternative: HuggingFace sentence transformers

4. **Vector Store** (`rag/vectorstore.py`)
   - ChromaDB for persistent storage
   - **Hybrid Search**: Combines semantic + keyword (BM25) search

5. **LLM** (`rag/pipeline.py`)
   - Powered by Ollama (local inference)
   - Configurable model (default: llama3.2)

---

## 2. Implementation Details

### Hybrid Search Implementation

The application uses a hybrid search approach combining two methods:

#### Semantic Search (Embeddings)
- Uses transformer-based embeddings to capture semantic meaning
- Cosine similarity for document ranking

#### Keyword Search (BM25)
- Okapi BM25 algorithm for keyword-based retrieval
- Efficient for exact term matching

#### Combining Results (alpha parameter)

```python
# alpha = 1.0 → semantic-only
# alpha = 0.0 → keyword-only  
# alpha = 0.5 → balanced (default)
```

The results are merged using weighted scoring:
```python
combined_score = (alpha × semantic_score) + ((1 - alpha) × keyword_score)
```

### Key Classes & Methods

#### RAGPipeline (`rag/pipeline.py`)
```python
# Main retrieval method
def retrieve(query, k=4, use_hybrid=True, alpha=0.5):
    """Retrieve relevant documents using hybrid or semantic search"""

# Generate answer from retrieved context
def generate_answer(query, use_hybrid=True, alpha=0.5):
    """Generate answer using RAG with optional hybrid search"""
```

#### VectorStore (`rag/vectorstore.py`)
```python
# Hybrid search method
def hybrid_search(query, k=4, alpha=0.5):
    """Combine semantic and keyword search"""

# Traditional semantic search
def similarity_search(query, k=4):
    """Pure semantic search using embeddings"""
```

---

## 3. Setup & Installation

### Prerequisites

1. **Python 3.10+**
2. **Ollama** (https://ollama.ai/)
3. **Git** (for version control)

### Installation Steps

```bash
# Clone the repository
git clone https://github.com/yugalrk/RRA.git
cd RAG

# Install dependencies using uv
uv sync

# Or using pip
pip install -e .
```

### Pull Required Models

```bash
# Pull the main LLM model
ollama pull llama3.2

# Pull the embedding model
ollama pull nomic-embed-text
```

---

## 4. Running the Application

### Option 1: REST API Server

```bash
python main.py
```

The API will be available at:
- **API**: http://localhost:8000
- **Docs**: http://localhost:8000/docs

### Option 2: Streamlit Web UI

```bash
python start_streamlit.py
```

The Streamlit app will open at: http://localhost:8501

### Option 3: Docker

```bash
docker-compose up --build
```

---

## 5. API Usage Examples

### Query with Default Settings (Hybrid Search)

```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is machine learning?"}'
```

### Query with Semantic-Only Search

```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is machine learning?", "use_hybrid": false}'
```

### Query with Keyword-Only Search

```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query": "machine learning", "use_hybrid": true, "alpha": 0.0}'
```

---

## 6. Configuration

All configuration is managed through environment variables or `.env` file:

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_BASE_URL` | http://localhost:11434 | Ollama server URL |
| `OLLAMA_MODEL` | llama3.2 | LLM model name |
| `OLLAMA_EMBED_MODEL` | nomic-embed-text | Embedding model |
| `DOCUMENTS_DIR` | documents | Documents folder |
| `CHUNK_SIZE` | 1000 | Text chunk size |
| `CHUNK_OVERLAP` | 200 | Chunk overlap |
| `TOP_K` | 4 | Documents to retrieve |
| `PERSIST_DIRECTORY` | data/chroma_db | Vector store path |

---

## 7. Directory Structure

```
RAG/
├── documents/           # Place your documents here
│   ├── *.pdf
│   ├── *.txt
│   └── ...
├── rag/                # Main application code
│   ├── __init__.py
│   ├── api.py          # API endpoints
│   ├── config.py       # Configuration
│   ├── embeddings.py   # Embedding models
│   ├── loaders.py      # Document loaders
│   ├── logging_.py     # Logging setup
│   ├── main.py         # FastAPI app
│   ├── pipeline.py     # RAG pipeline
│   ├── streamlit_app.py # Streamlit UI
│   ├── text_splitter.py # Text chunking
│   └── vectorstore.py  # Vector store + hybrid search
├── data/               # Data storage
│   └── chroma_db/      # Persisted vector database
├── main.py             # API entry point
├── start_streamlit.py  # Streamlit entry point
├── pyproject.toml      # Project dependencies
├── docker-compose.yml  # Docker configuration
├── Dockerfile          # Docker image
└── .env.example        # Environment template
```

---

## 8. Development Workflow

### Adding New Features

1. **Make changes** in the appropriate module
2. **Test locally** with `python main.py` or `python start_streamlit.py`
3. **Commit changes**:
   ```bash
   git add -A
   git commit -m "Description of changes"
   ```
4. **Push to GitHub**:
   ```bash
   git push rag main
   ```

### Code Quality

```bash
# Format code
ruff check --fix .

# Type checking
mypy rag/

# Run tests
pytest
```

---

## 9. Troubleshooting

### Common Issues

1. **Ollama Connection Failed**
   - Ensure Ollama is running: `ollama serve`
   - Check the base URL in `.env`

2. **Out of Memory**
   - Reduce `CHUNK_SIZE` in configuration
   - Use a smaller model

3. **No Documents Found**
   - Check `documents/` folder exists
   - Verify file formats are supported

4. **Import Errors**
   - Run `uv sync` to install dependencies
   - Ensure virtual environment is activated

---

## 10. Future Enhancements

Possible improvements for the application:

1. **Multi-modal Support**
   - Image-based document processing
   - Audio transcription

2. **Advanced Retrieval**
   - Re-ranking models
   - Query expansion

3. **User Management**
   - Authentication
   - Document access control

4. **Monitoring**
   - Usage analytics
   - Performance metrics

---

## Summary

This RAG application demonstrates a complete implementation of document-based question answering using:

- **Hybrid search** combining semantic and keyword approaches for better retrieval
- **Local LLM inference** with Ollama for privacy and cost savings
- **Multiple interfaces** (API + Streamlit)
- **Production-ready** features (logging, error handling, Docker)

The hybrid search approach ensures that:
- Semantic search captures contextual meaning
- BM25 handles exact keyword matching
- Combined results provide the best of both worlds
