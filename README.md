# RAG Application

A production-ready Retrieval Augmented Generation (RAG) application that uses local AI to answer questions about your documents.

## What is This?

This application lets you upload documents (PDFs, text files, Word docs, etc.) and ask questions about them. It uses a hybrid search approach—combining semantic understanding with keyword matching—to find the most relevant information and generate accurate answers.

## Key Features

- **Hybrid Search**: Combines semantic (AI understanding) and keyword (BM25) search for better results
- **Local AI**: Runs entirely on your machine using Ollama—no external APIs or internet required
- **Multi-format Support**: Works with TXT, Markdown, PDF, DOCX, and HTML files
- **Easy Interface**: Simple web UI for uploading documents and asking questions

## Quick Start

1. Install dependencies: `uv sync`
2. Start Ollama and pull required models
3. Add your documents to the `documents/` folder
4. Run the app: `python -m rag.main`

Visit http://localhost:8000 to use the application.

## How It Works

The app uses hybrid search to find relevant content from your documents. It combines:
- **Semantic Search**: Understands the meaning behind your questions
- **Keyword Search**: Finds exact matches for specific terms

This combination ensures you get both accurate, context-aware answers and precise keyword matches.

## License

MIT License
