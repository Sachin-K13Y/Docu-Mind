"""
retriever.py  —  Embed the user query and fetch the most relevant chunks
"""

import logging
from rag.embeddings import get_query_embedding
from rag.vectorstore import query_collection

logger = logging.getLogger(__name__)

# Minimum similarity threshold — chunks below this are ignored
SCORE_THRESHOLD = 0.03


def retrieve_chunks(
    question: str,
    doc_id: str | None = None,
    top_k: int = 5,
) -> list[dict]:
    """
    1. Embed the question.
    2. Search ChromaDB for top_k nearest chunks.
    3. Filter by similarity threshold.
    4. Return ranked list of chunk dicts.

    Each chunk dict:
        text      : str
        metadata  : { doc_id, filename, page_num, chunk_index }
        score     : float  (0–1, higher = more relevant)
    """
    query_embedding = get_query_embedding(question)
    results = query_collection(query_embedding, doc_id=doc_id, n_results=top_k)

    chunks = []

    if not results["documents"] or not results["documents"][0]:
        logger.warning(f"No documents found in ChromaDB for question: {question}")
        return chunks

    logger.info(f"Total results returned: {len(results['documents'][0])}")

    for text, meta, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        # ChromaDB cosine distance → similarity score
        score = 1.0 - distance
        logger.info(f"Chunk score: {score:.4f}, threshold: {SCORE_THRESHOLD}, passed: {score >= SCORE_THRESHOLD}")

        if score >= SCORE_THRESHOLD:
            chunks.append({"text": text, "metadata": meta, "score": score})

    # Sort by descending relevance (should already be sorted, but explicit is safer)
    chunks.sort(key=lambda c: c["score"], reverse=True)

    return chunks
