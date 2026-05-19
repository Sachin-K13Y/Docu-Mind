"""
reranker.py — Cross-Encoder Re-Ranking

Why Cross-Encoders?
-------------------
Bi-encoders (like all-MiniLM-L6-v2) encode query and document SEPARATELY,
then compare embeddings. Fast but loses cross-attention signal.

Cross-encoders process (query, document) pairs TOGETHER through the full
transformer stack — every query token can attend to every document token.
This gives much richer relevance signals at the cost of speed.

Typical workflow:
  Retrieve 20-50 candidates with bi-encoder (cheap) →
  Re-rank top 20-50 with cross-encoder (expensive but small set) →
  Return top 5 to LLM

Model: cross-encoder/ms-marco-MiniLM-L-6-v2
  • Trained on MS MARCO passage ranking (530k+ query-passage pairs)
  • ~22M params, fast on CPU (~10ms per pair)
  • Returns logit scores (higher = more relevant)
  • Downloaded once, cached locally (~85 MB)
"""

import logging
from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)

# Singleton cross-encoder model
_model: CrossEncoder | None = None

CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def _get_model() -> CrossEncoder:
    global _model
    if _model is None:
        logger.info(f"Loading cross-encoder model: {CROSS_ENCODER_MODEL}")
        _model = CrossEncoder(CROSS_ENCODER_MODEL, max_length=512)
        logger.info("Cross-encoder model loaded")
    return _model


def rerank_chunks(
    question: str,
    chunks: list[dict],
    top_k: int = 5,
) -> list[dict]:
    """
    Re-rank a list of retrieved chunks using a cross-encoder.

    Args:
        question : user query
        chunks   : list of chunk dicts (must have 'text' key)
        top_k    : how many to return after re-ranking

    Returns:
        top_k chunks sorted by cross-encoder score (descending).
        Each chunk gets a 'rerank_score' field added.
        The original 'score' (bi-encoder similarity) is preserved as 'retrieval_score'.
    """
    if not chunks:
        return []

    model = _get_model()

    # Build (query, passage) pairs for the cross-encoder
    pairs = [(question, chunk["text"]) for chunk in chunks]

    logger.info(f"Cross-encoder: scoring {len(pairs)} (query, passage) pairs")

    # Score all pairs at once (batched internally by the model)
    scores = model.predict(pairs)

    # Attach scores and sort
    for chunk, score in zip(chunks, scores):
        chunk["rerank_score"] = float(score)
        chunk["retrieval_score"] = chunk.get("score", 0.0)
        chunk["score"] = float(score)  # override score with rerank score

    ranked = sorted(chunks, key=lambda c: c["rerank_score"], reverse=True)[:top_k]

    logger.info(
        f"Re-ranking complete: top score={ranked[0]['rerank_score']:.4f}, "
        f"bottom score={ranked[-1]['rerank_score']:.4f}" if ranked else "no results"
    )
    return ranked
