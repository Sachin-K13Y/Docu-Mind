# DocuMind v2 — Production-Grade RAG Assistant

> A full-stack RAG system demonstrating advanced retrieval techniques: Hybrid Search, Query Transformation, Cross-Encoder Re-ranking, RAGAS Evaluation, Multi-Format Ingestion, and CI/CD evaluation pipelines.

![Tech Stack](https://img.shields.io/badge/LLM-Llama%203%20(Groq)-orange)
![Embeddings](https://img.shields.io/badge/Embeddings-all--MiniLM--L6--v2-blue)
![VectorDB](https://img.shields.io/badge/VectorDB-ChromaDB-green)
![Backend](https://img.shields.io/badge/Backend-FastAPI-009688)
![Frontend](https://img.shields.io/badge/Frontend-Next.js%2014-black)
![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF)

---

## ✨ Feature Matrix

| Feature | Status | Impact |
|---------|--------|--------|
| Hybrid Search (BM25 + Dense + RRF) | ✅ Implemented | +5-15% NDCG@10 vs dense-only |
| Query Transformation (HyDE, Step-Back, Multi-Query) | ✅ Implemented | +10-20% recall on complex queries |
| Cross-Encoder Re-Ranking | ✅ Implemented | +6-9% MRR@10 |
| RAGAS Evaluation Dashboard | ✅ Implemented | Faithfulness, Relevancy, Precision, Recall |
| Chunking Strategy Benchmarks | ✅ Implemented | 4 strategies compared with metrics |
| Multi-Format Ingestion | ✅ Implemented | PDF, DOCX, HTML, Code, TXT, MD |
| Docker + CI Eval Pipeline | ✅ Implemented | GitHub Actions with eval gate |
| docs/learnings/ + docs/benchmarks/ | ✅ Implemented | Deep-dive notes on each technique |

---

## Architecture (v2)

```
User Query
   │
   ▼
Query Transformation (HyDE / Step-Back / Multi-Query)
   │
   ▼
Hybrid Retrieval: BM25 (sparse) + Dense (ChromaDB cosine)
   │ ← Reciprocal Rank Fusion (RRF)
   ▼
Cross-Encoder Re-Ranking (ms-marco-MiniLM-L-6-v2)
   │
   ▼
Top-K Chunks → Groq (Llama 3 8B) → Grounded Answer
   │
   ▼
RAGAS Evaluation: Faithfulness · Relevancy · Precision · Recall
```

**Ingestion Pipeline:**
```
File Upload (PDF / DOCX / HTML / Code / TXT / MD)
   │ ← format auto-detection
   ▼
Text Extraction → Smart Chunking → Embedding (all-MiniLM-L6-v2)
   │
   ▼
ChromaDB (persistent, cosine similarity)
```

---

## Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| LLM | Llama 3 8B via Groq | Free, fast generation |
| Embeddings | all-MiniLM-L6-v2 | Dense retrieval (384-dim) |
| Sparse Retrieval | BM25 (rank-bm25) | Keyword / exact match |
| Fusion | Reciprocal Rank Fusion | Combine BM25 + dense |
| Re-ranking | ms-marco-MiniLM-L-6-v2 | Cross-encoder re-scoring |
| Vector DB | ChromaDB (persistent) | Nearest-neighbour search |
| Backend | FastAPI | Async API, auto-docs |
| Frontend | Next.js 14 + Tailwind | App Router, TypeScript |
| Evaluation | LLM-as-Judge (RAGAS-style) | Faithfulness, precision, recall |
| CI/CD | GitHub Actions | Automated eval pipeline |

---

## Getting Started

### 1. Backend Setup

```bash
cd backend
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Environment Variables

```bash
cp .env.example .env
# Paste your GROQ_API_KEY (free at console.groq.com)
```

### 3. Run Backend

```bash
python3 main.py
# API: http://localhost:8000
# Docs: http://localhost:8000/docs
```

### 4. Run Frontend

```bash
cd ../frontend
npm install
npm run dev
# App: http://localhost:3000
```

### 5. Docker (one-command startup)

```bash
cp .env.example .env  # add GROQ_API_KEY
docker-compose up --build
```

---

## API Reference

### Core Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Health check + feature list |
| `POST` | `/upload` | Upload & index any supported document |
| `POST` | `/chat` | Q&A with advanced retrieval options |
| `GET` | `/documents` | List all indexed documents |
| `DELETE` | `/documents/{id}` | Remove a document |

### Evaluation Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/evaluate` | Run RAGAS metrics on a response |
| `GET` | `/eval-history` | All past evaluation results |

### Benchmarking Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/benchmark-chunking` | Compare 4 chunking strategies |

### Chat Request Options

```json
{
  "question": "What is transformer attention?",
  "document_id": "optional-uuid",
  "retrieval_mode": "dense | hybrid",
  "query_mode": "raw | hyde | step_back | multi_query",
  "rerank": false,
  "top_k": 5
}
```

---

## Supported File Formats

| Format | Extension | Extraction Method |
|--------|-----------|------------------|
| PDF | `.pdf` | PyMuPDF (page-by-page) |
| Word Document | `.docx` | python-docx (paragraph + table) |
| HTML/Web | `.html`, `.htm` | BeautifulSoup (heading-based sections) |
| Python | `.py` | def/class boundary chunking |
| JavaScript/TypeScript | `.js`, `.ts`, `.jsx`, `.tsx` | function/export boundary |
| Java, C#, Swift, Kotlin | `.java`, `.cs`, `.swift`, `.kt` | class/method boundary |
| C/C++, Go, Rust, Ruby, PHP | `.c`, `.cpp`, `.go`, `.rs`, `.rb`, `.php` | 80-line fixed chunks |
| Markdown | `.md`, `.markdown` | Paragraph-based sections |
| Plain Text | `.txt` | Paragraph-based sections |

---

## Project Structure

```
rag-assistant/
├── backend/
│   ├── main.py                     # FastAPI app — all routes
│   ├── requirements.txt
│   ├── Dockerfile
│   ├── .env.example
│   ├── rag/
│   │   ├── ingestion.py            # Multi-format extraction + chunking
│   │   ├── embeddings.py           # Sentence-Transformers bi-encoder
│   │   ├── vectorstore.py          # ChromaDB CRUD + get_all_chunks()
│   │   ├── retriever.py            # Dense retrieval
│   │   ├── hybrid_retriever.py     # ✨ BM25 + Dense + RRF
│   │   ├── query_transformer.py    # ✨ HyDE, Step-Back, Multi-Query
│   │   ├── reranker.py             # ✨ Cross-encoder re-ranking
│   │   ├── evaluator.py            # ✨ RAGAS-style metrics
│   │   ├── chunking_benchmark.py   # ✨ 4-strategy benchmark
│   │   └── generator.py            # Groq (Llama 3) generation
│   └── scripts/
│       └── run_eval_suite.py       # ✨ CI evaluation script
│
├── frontend/
│   ├── app/
│   │   ├── page.tsx                # Main chat UI + settings panel
│   │   ├── eval/page.tsx           # ✨ RAGAS dashboard
│   │   └── layout.tsx
│   ├── components/
│   │   ├── ChatBox.tsx             # Chat UI (retrieval mode aware)
│   │   ├── FileUpload.tsx          # Drag-and-drop uploader
│   │   └── SourceCard.tsx          # Citation display
│   └── lib/
│       └── api.ts                  # Typed API client (updated)
│
├── docs/
│   ├── learnings/
│   │   ├── 01-hybrid-search.md     # ✨ BM25 + RRF deep dive
│   │   ├── 02-query-transformation.md  # ✨ HyDE + Step-Back
│   │   ├── 03-cross-encoder-reranking.md  # ✨ Cross-encoder
│   │   └── 04-ragas-evaluation.md  # ✨ RAGAS metrics
│   └── benchmarks/
│       └── chunking-strategies.md  # ✨ 4-strategy comparison
│
├── docker-compose.yml              # ✨ One-command startup
└── .github/
    └── workflows/
        └── eval-ci.yml             # ✨ CI eval pipeline
```

---

## RAGAS Metrics Explained

| Metric | What It Measures | Target |
|--------|-----------------|--------|
| **Faithfulness** | Answers grounded in context (anti-hallucination) | > 0.80 |
| **Answer Relevancy** | Answer addresses the question asked | > 0.85 |
| **Context Precision** | Retrieved chunks are relevant (low noise) | > 0.70 |
| **Context Recall** | Context covers all needed facts (requires reference) | > 0.75 |
| **Composite** | Weighted average of above | > 0.75 |

---

## CI Evaluation Pipeline

The GitHub Actions workflow (`.github/workflows/eval-ci.yml`):

1. **Lint** — Ruff + mypy on all Python files
2. **Unit Tests** — pytest on `backend/tests/`
3. **RAG Eval Pipeline** — Starts the backend, uploads sample docs, runs 3 test queries in dense + hybrid mode, evaluates all RAGAS metrics, fails if composite < 0.50
4. **Docker Build** — Validates the backend image builds and starts

Eval results are uploaded as CI artifacts (retained 30 days) for regression tracking.

---

## Learning Resources

See `docs/learnings/` for in-depth notes on each technique:

- [Hybrid Search (BM25 + Dense + RRF)](docs/learnings/01-hybrid-search.md)
- [Query Transformation (HyDE + Step-Back)](docs/learnings/02-query-transformation.md)
- [Cross-Encoder Re-Ranking](docs/learnings/03-cross-encoder-reranking.md)
- [RAGAS Evaluation](docs/learnings/04-ragas-evaluation.md)
- [Chunking Strategy Benchmarks](docs/benchmarks/chunking-strategies.md)

---

Built as a portfolio project demonstrating production-grade GenAI engineering.
