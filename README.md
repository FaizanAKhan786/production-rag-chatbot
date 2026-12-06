<div align="center">
  <a href="https://github.com/FaizanAKhan786/production-rag-chatbot"><img src="docs/project-showcase.svg" alt="production-rag-chatbot conceptual AI system architecture artwork" width="100%" /></a>
  <br />


# Production RAG Chatbot
### Hybrid retrieval and locally served answers

**FastAPI · BM25 · ChromaDB · Cross-encoder reranking · Ollama**

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Stack](https://img.shields.io/badge/Stack-Hybrid%20RAG-6D5DF5)
![Status](https://img.shields.io/badge/Status-Self--hosted%20project-0D9488)

[Quick start](#quick-start) · [Architecture](#architecture) · [Evaluation](#evaluation-and-tests) · [Source](https://github.com/FaizanAKhan786/production-rag-chatbot)

</div>

## Overview

A **retrieval-augmented generation chatbot** built to answer questions grounded in locally indexed documents. Unlike a plain vector search example, it demonstrates lexical and embedding retrieval, reciprocal-rank fusion, reranking and streaming responses.

| Step | Implementation |
| --- | --- |
| Input | Local PDF/text document corpus |
| Processing | Document extraction, chunking and metadata |
| Indexing | ChromaDB dense vectors + BM25 lexical index |
| Ranking | Hybrid retrieval, RRF fusion and reranking |
| Generation | Local Ollama model (with offline fallback) |
| Interface | FastAPI routes + a lightweight built-in web UI |

## Architecture

```mermaid
flowchart TD
    D["PDF / text corpus"] --> I["Extraction + chunking"]
    I --> E["Sentence embeddings (BGE-large)"]
    E --> V["Chroma vector index"]
    I --> B["BM25 index"]
    U["Question from browser"] --> A["FastAPI /chat"]
    A --> H["Hybrid retriever"]
    V --> H
    B --> H
    H --> F["Reciprocal Rank Fusion"]
    F --> R["Cross-encoder reranker"]
    R --> O["Ollama model + grounded prompt"]
    O --> S["Streamed answer (SSE)"]
    S --> U
```

## Key Features

- **Hybrid Retrieval**: Combines BM25Okapi lexical retrieval with dense vector embeddings (`BAAI/bge-large-en-v1.5`) stored in ChromaDB.
- **Reciprocal Rank Fusion (RRF)**: Ranks candidates dynamically ($k=60$) without artificial score normalization.
- **Cross-Encoder Reranking**: Applies `BAAI/bge-reranker-v2-m3` to top candidates with confidence filtering to prevent hallucinations.
- **Structure-Aware Chunking**: Respects Markdown and PDF headers, inserting breadcrumbs (`[Section > Subsection]`) into chunk metadata.
- **Multi-Turn Memory & Query Rewriting**: Persists chat sessions in SQLite and rewrites follow-up queries into standalone search queries before retrieval.
- **Live Document Management & Source Filtering**: Upload/delete PDFs, Markdown, and TXT files directly from the UI drawer with hot BM25/ChromaDB reloading and per-document search scoping.
- **Swappable LLM Backends**: Supports local Ollama (`LLM_PROVIDER=ollama`) and OpenAI-compatible endpoints (`LLM_PROVIDER=openai` for OpenAI, vLLM, LM Studio, or Groq).
- **Streaming over SSE**: Real-time token delivery via Server-Sent Events with safe Markdown rendering, clickable `[1]`/`[2]` citation chips, and latency telemetry.
- **Graceful Degradation**: If the local Ollama backend is offline, the system safely falls back to streaming grounded extracted passages and citation cards.
- **Production Observability**: Structured JSON logging (`structlog`), token-bucket rate limiting, and component health monitoring (`/health`).

## Quick start

**Requirements:** Python 3.11+, Ollama (optional for full generation). A first run will cache embeddings/reranker weights locally.

### 1. Clone & Setup Environment
```bash
git clone https://github.com/FaizanAKhan786/production-rag-chatbot.git
cd production-rag-chatbot
python -m venv .venv

# On Windows:
.\.venv\Scripts\activate
# On Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
cp .env.example .env
```

### 2. (Optional) Run Ollama
```bash
ollama run qwen2.5:14b
```

### 3. Ingest Documents
Place PDFs, Markdown, or text files into `data/corpus/` and index:
```bash
python scripts/ingest.py --corpus-dir data/corpus
```

### 4. Launch Server
- **On Windows**: Double-click `run_server.bat` or run:
  ```powershell
  .\run_server.ps1
  ```
- **Manual Launch**:
  ```bash
  uvicorn src.api.main:app --host 0.0.0.0 --port 8000
  ```

Open the UI in your browser at [http://localhost:8000](http://localhost:8000).

## Docker Deployment

Run the complete stack (app + Ollama) using Docker Compose:
```bash
docker compose up --build
```

## Evaluation and tests

```bash
# Run unit and integration tests
pytest tests/ -v

# Run held-out evaluation benchmark
python scripts/run_eval.py --no-llm
```

The evaluation and retrieval utilities are in [`src/eval/`](src/eval/) and [`scripts/`](scripts/).

## API Endpoints

- `GET /`: Serves the vanilla HTML/CSS/JS chat UI.
- `GET /health`: Component health check (ChromaDB, BM25, Reranker, LLM).
- `POST /chat`: Multi-turn SSE streaming chat endpoint with query rewriting, `source_filter` scoping, input validation, and rate limiting.
- `GET /documents`: List indexed documents, chunk counts, and sections.
- `POST /documents/upload`: Upload and live-index a PDF, Markdown, or TXT file.
- `DELETE /documents/{file_hash}`: Delete a document and rebuild the BM25 index.
- `GET /sessions`: List saved multi-turn chat sessions.
- `GET /sessions/{session_id}`: Retrieve message history and citations for a session.
- `DELETE /sessions/{session_id}`: Delete a saved session.

## Project Structure

```
├── .env.example              # Environment variables template
├── Dockerfile                # Multi-stage production container
├── docker-compose.yml        # App + Ollama deployment
├── pyproject.toml            # Project metadata and dependencies
├── requirements.txt          # Locked dependencies
├── run_server.bat / .ps1     # Quick launcher scripts
├── scripts/
│   ├── ingest.py             # Corpus indexing CLI
│   ├── test_retrieval.py     # Retrieval pipeline sanity check
│   └── run_eval.py           # Benchmark evaluation harness
├── src/
│   ├── api/                  # FastAPI app, routes, schemas, middleware
│   ├── ingestion/            # Loaders, chunker, embedder, pipeline
│   ├── retrieval/            # BM25, VectorStore, Hybrid, Reranker
│   ├── llm/                  # Client abstraction, prompt template, streaming
│   └── eval/                 # Metrics, benchmark harness, test fixtures
├── static/                   # Pure HTML/CSS/JS frontend UI
└── tests/                    # Pytest unit and integration test suite
```

## Boundaries & Verification

The project is intended for **self-hosted experimentation and engineering demonstration**. Adding documents does not guarantee accurate answers; inspect citations and evaluate retrieval quality for your use case.

- [Verification & Benchmark Protocol](docs/QUALITY.md): Reproducible test and evaluation guide.
- [Issues](https://github.com/FaizanAKhan786/production-rag-chatbot/issues) · [GitHub profile](https://github.com/FaizanAKhan786)

## License

MIT License.
