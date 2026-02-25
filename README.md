# RAG Application

A production-ready Retrieval Augmented Generation (RAG) application that uses Ollama for local LLM inference. The application allows you to load documents from a local folder and ask questions about them.

## Features

- **Multi-format Document Support**: Load TXT, Markdown, PDF, DOCX, and HTML files
- **Hybrid Search**: Combines semantic (embedding-based) and keyword (BM25) search for better retrieval
- **Configurable Search**: Adjust the balance between semantic and keyword search using the alpha parameter
- **Semantic Search**: Uses embeddings for intelligent document retrieval
- **Local LLM**: Powered by Ollama for private, offline-capable inference
- **REST API**: FastAPI-based endpoints for easy integration
- **Streamlit UI**: Interactive web interface for easy document querying
- **Production Ready**: Includes logging, error handling, Docker support

## Prerequisites

- Python 3.10+
- [Ollama](https://ollama.ai/) installed and running
- For embeddings: ~500MB disk space for the embedding model

## Quick Start

### 1. Install Dependencies

```bash
# Using uv (recommended)
uv sync

# Or using pip
pip install -e .
```

### 2. Start Ollama

Make sure Ollama is running with the required models:

```bash
# Pull the main model (e.g., llama3.2)
ollama pull llama3.2

# Pull the embedding model
ollama pull nomic-embed-text
```

### 3. Add Your Documents

Place your documents in the `documents/` folder. The application will automatically process them.

### 4. Start the Server

```bash
python -m rag.main
```

The API will be available at http://localhost:8000

### 5. Use the API

Visit the interactive API documentation at http://localhost:8000/docs

## Configuration

Create a `.env` file based on `.env.example` to customize settings:

```bash
cp .env.example .env
# Edit .env with your preferred settings
```

Key configuration options:
- `OLLAMA_BASE_URL`: Ollama server URL (default: http://localhost:11434)
- `OLLAMA_MODEL`: LLM model to use (default: llama3.2)
- `DOCUMENTS_DIR`: Directory containing your documents (default: documents)
- `CHUNK_SIZE`: Size of text chunks (default: 1000)
- `TOP_K`: Number of documents to retrieve (default: 4)

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/v1/query` | POST | Ask a question |
| `/api/v1/status` | GET | Get system status |
| `/api/v1/documents/load` | POST | Reload documents |
| `/api/v1/documents/upload` | POST | Upload a document |
| `/api/v1/documents/clear` | DELETE | Clear all documents |
| `/api/v1/documents/rebuild` | POST | Rebuild the index |

### Example Query

```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is RAG?", "return_context": true}'
```

## Docker Deployment

### Using Docker Compose

```bash
docker-compose up --build
```

### Using Docker

```bash
# Build the image
docker build -t rag-app .

# Run the container
docker run -p 8000:8000 \
  -v ./documents:/app/documents \
  -v ./data:/app/data \
  -e OLLAMA_BASE_URL=http://host.docker.internal:11434 \
  rag-app
```

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        FastAPI Server                        │
│                      (rag/main.py)                           │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│                      RAG Pipeline                           │
│                    (rag/pipeline.py)                        │
│  ┌───────────┐  ┌────────────┐  ┌─────────────────────┐  │
│  │  Loader   │─▶│  Chunker   │─▶│     Vector Store    │  │
│  └───────────┘  └────────────┘  └──────────┬──────────┘  │
└─────────────────────────────────────────────┼──────────────┘
                                              │
                                              ▼
┌─────────────────────────────────────────────────────────────┐
│                      Ollama LLM                            │
│                    (Local Inference)                        │
└─────────────────────────────────────────────────────────────┘
```

## Development

### Running Tests

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest

# Run with coverage
pytest --cov=rag
```

### Code Quality

```bash
# Format code
ruff check --fix .

# Type checking
mypy rag/
```

## Troubleshooting

### Ollama Connection Issues

If you can't connect to Ollama, make sure:
1. Ollama is running: `ollama serve`
2. The model is pulled: `ollama list`
3. The base URL is correct in your `.env` file

### Out of Memory

If you encounter memory issues:
1. Reduce `CHUNK_SIZE` in your configuration
2. Use a smaller Ollama model
3. Process documents in smaller batches

### Embedding Model Issues

The application uses `nomic-embed-text` by default for embeddings. If you want to use HuggingFace embeddings instead, update the `embeddings_model` setting.

## License

MIT License
