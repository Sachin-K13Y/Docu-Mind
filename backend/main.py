from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Literal
import uvicorn
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

from rag.ingestion import process_document, SUPPORTED_EXTENSIONS
from rag.retriever import retrieve_chunks
from rag.generator import generate_answer
from rag.vectorstore import list_documents, delete_document, get_all_chunks
from rag.hybrid_retriever import retrieve_chunks_hybrid
from rag.query_transformer import transform_query
from rag.reranker import rerank_chunks
from rag.evaluator import evaluate_rag_response, load_eval_history
from rag.chunking_benchmark import benchmark_chunking_strategies

app = FastAPI(
    title="DocuMind — Advanced RAG API",
    version="2.0.0",
    description="""
Production-grade RAG API featuring:
- **Hybrid Search**: BM25 + Dense + Reciprocal Rank Fusion
- **Query Transformation**: HyDE, Step-Back, Multi-Query
- **Cross-Encoder Re-Ranking**: ms-marco-MiniLM-L-6-v2
- **RAGAS Evaluation**: Faithfulness, Relevancy, Precision, Recall
- **Multi-Format Ingestion**: PDF, DOCX, HTML, Code files, TXT, MD
""",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Request / Response Models ────────────────────────────────────────────────

class ChatRequest(BaseModel):
    question: str
    document_id: str | None = None
    retrieval_mode: Literal["dense", "hybrid"] = "dense"
    query_mode: Literal["raw", "hyde", "step_back", "multi_query"] = "raw"
    rerank: bool = False
    top_k: int = 5


class ChatResponse(BaseModel):
    answer: str
    sources: list[dict]
    chunks_used: int
    retrieval_info: dict  # mode, query_mode, transformation applied, scores


class EvaluateRequest(BaseModel):
    question: str
    answer: str
    context_chunks: list[dict]
    reference_answer: str | None = None
    retrieval_mode: str = "dense"
    query_mode: str = "raw"
    reranked: bool = False


class BenchmarkRequest(BaseModel):
    text: str  # sample text to benchmark chunking strategies on


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {
        "status": "ok",
        "version": "2.0.0",
        "features": [
            "hybrid_search",
            "query_transformation",
            "cross_encoder_reranking",
            "ragas_evaluation",
            "multi_format_ingestion",
            "chunking_benchmarks",
        ],
    }


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Upload and index a document.

    Supported formats: PDF, DOCX, HTML, Python, JS/TS, Java, C/C++, Go, Rust, TXT, MD
    """
    logger.info(f"Upload request: filename={file.filename}, content_type={file.content_type}")

    ext = Path(file.filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {ext}. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )

    content = await file.read()
    logger.info(f"File read successfully: {len(content)} bytes")

    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        doc_id, chunk_count = process_document(content, file.filename)
        logger.info(f"Document processed: doc_id={doc_id}, chunks={chunk_count}")
    except Exception as e:
        logger.error(f"Processing failed: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")

    return {
        "document_id": doc_id,
        "filename": file.filename,
        "file_type": ext.lstrip("."),
        "chunks_created": chunk_count,
        "status": "processed",
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Retrieve relevant chunks and generate an answer.

    Advanced options:
    - **retrieval_mode**: `dense` (default) or `hybrid` (BM25 + Dense + RRF)
    - **query_mode**: `raw` (default), `hyde`, `step_back`, or `multi_query`
    - **rerank**: `true` to apply cross-encoder re-ranking after retrieval
    - **top_k**: number of chunks to retrieve (default 5)
    """
    logger.info(
        f"Chat request: question='{request.question[:60]}', "
        f"retrieval={request.retrieval_mode}, query_mode={request.query_mode}, "
        f"rerank={request.rerank}, doc_id={request.document_id}"
    )

    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    # ── Step 1: Query Transformation ─────────────────────────────────────────
    transform_result = transform_query(request.question, request.query_mode)
    primary_query = transform_result["primary_query"]
    extra_queries = transform_result.get("extra_queries", [])

    logger.info(f"Query transformation: {transform_result['transformation']}")

    # ── Step 2: Retrieval ─────────────────────────────────────────────────────
    retrieve_k = min(request.top_k * 4, 20) if request.rerank else request.top_k

    if request.retrieval_mode == "hybrid":
        # Fetch full corpus for BM25
        all_chunks = get_all_chunks(doc_id=request.document_id)
        if not all_chunks:
            chunks = []
        else:
            chunks = retrieve_chunks_hybrid(
                primary_query,
                all_chunks=all_chunks,
                doc_id=request.document_id,
                top_k=retrieve_k,
            )

            # Multi-query: retrieve for each extra query, deduplicate
            if extra_queries:
                seen_ids = {c["id"] for c in chunks}
                for q in extra_queries[:2]:  # limit to 2 extra queries
                    extra = retrieve_chunks_hybrid(q, all_chunks=all_chunks,
                                                   doc_id=request.document_id, top_k=retrieve_k)
                    for c in extra:
                        if c["id"] not in seen_ids:
                            chunks.append(c)
                            seen_ids.add(c["id"])
    else:
        # Dense retrieval
        chunks = retrieve_chunks(primary_query, doc_id=request.document_id, top_k=retrieve_k)

        if extra_queries:
            seen_texts = {c["text"] for c in chunks}
            for q in extra_queries[:2]:
                extra = retrieve_chunks(q, doc_id=request.document_id, top_k=retrieve_k)
                for c in extra:
                    if c["text"] not in seen_texts:
                        chunks.append(c)
                        seen_texts.add(c["text"])

    logger.info(f"Retrieved {len(chunks)} chunks before re-ranking")

    if not chunks:
        logger.warning(f"No relevant chunks found for: {request.question}")
        return ChatResponse(
            answer="I couldn't find any relevant content in the uploaded documents to answer your question. Please try rephrasing or upload a more relevant document.",
            sources=[],
            chunks_used=0,
            retrieval_info={
                "retrieval_mode": request.retrieval_mode,
                "query_mode": request.query_mode,
                "transformation": transform_result["transformation"],
                "reranked": False,
                "chunks_before_rerank": 0,
            },
        )

    # ── Step 3: Cross-Encoder Re-Ranking ─────────────────────────────────────
    chunks_before_rerank = len(chunks)
    reranked = False

    if request.rerank and len(chunks) > 0:
        chunks = rerank_chunks(request.question, chunks, top_k=request.top_k)
        reranked = True
        logger.info(f"Re-ranked to {len(chunks)} chunks")
    else:
        chunks = chunks[:request.top_k]

    # ── Step 4: Generate Answer ───────────────────────────────────────────────
    answer, sources = generate_answer(request.question, chunks)
    logger.info(f"Generated answer with {len(sources)} sources")

    return ChatResponse(
        answer=answer,
        sources=sources,
        chunks_used=len(chunks),
        retrieval_info={
            "retrieval_mode": request.retrieval_mode,
            "query_mode": request.query_mode,
            "transformation": transform_result["transformation"],
            "reranked": reranked,
            "chunks_before_rerank": chunks_before_rerank,
            "primary_query": primary_query if request.query_mode != "raw" else None,
        },
    )


@app.get("/documents")
def get_documents():
    """List all uploaded documents."""
    docs = list_documents()
    logger.info(f"Documents in database: {len(docs)}")
    return {"documents": docs}


@app.delete("/documents/{doc_id}")
def remove_document(doc_id: str):
    """Delete a document and all its chunks from the vector store."""
    try:
        delete_document(doc_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {"status": "deleted", "document_id": doc_id}


# ─── Evaluation Routes ────────────────────────────────────────────────────────

@app.post("/evaluate")
async def evaluate(request: EvaluateRequest):
    """
    Run RAGAS-inspired evaluation metrics on a RAG response.

    Metrics:
    - **faithfulness**: Is the answer grounded in the context?
    - **answer_relevancy**: Does the answer address the question?
    - **context_precision**: What fraction of retrieved chunks are relevant?
    - **context_recall**: Does the context cover all needed information? (requires reference_answer)
    """
    try:
        result = evaluate_rag_response(
            question=request.question,
            answer=request.answer,
            context_chunks=request.context_chunks,
            reference_answer=request.reference_answer,
            retrieval_mode=request.retrieval_mode,
            query_mode=request.query_mode,
            reranked=request.reranked,
        )
        return result
    except Exception as e:
        logger.error(f"Evaluation failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Evaluation failed: {str(e)}")


@app.get("/eval-history")
def get_eval_history():
    """Retrieve all past evaluation results for the dashboard."""
    history = load_eval_history()
    return {"evaluations": history, "total": len(history)}


# ─── Benchmarking Routes ──────────────────────────────────────────────────────

@app.post("/benchmark-chunking")
async def benchmark_chunking(request: BenchmarkRequest):
    """
    Benchmark 4 chunking strategies (word-level, sentence, recursive, semantic)
    on the provided text and return comparative metrics.
    """
    if len(request.text.split()) < 50:
        raise HTTPException(
            status_code=400,
            detail="Text must be at least 50 words for meaningful benchmarking."
        )
    try:
        results = benchmark_chunking_strategies(request.text)
        return {"strategies": results, "text_word_count": len(request.text.split())}
    except Exception as e:
        logger.error(f"Benchmark failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Benchmark failed: {str(e)}")


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
