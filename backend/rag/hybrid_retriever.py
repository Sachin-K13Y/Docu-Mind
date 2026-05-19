"""
hybrid_retriever.py — BM25 (sparse) + Dense (semantic) + Reciprocal Rank Fusion

Why Hybrid?
-----------
- Dense retrieval excels at semantic similarity ("fast car" ↔ "speedy automobile")
- BM25 excels at exact keyword match ("GPT-4o", "Article 51", specific names/codes)
- RRF fuses both ranked lists without needing score normalization
- Hybrid consistently outperforms either method alone (BEIR benchmarks: +5-15% NDCG@10)

RRF Formula:
    score(d) = Σ 1 / (k + rank_i(d))   where k=60 (standard constant)
"""

import logging
from rank_bm25 import BM25Okapi
from rag.embeddings import get_query_embedding
from rag.vectorstore import query_collection

logger = logging.getLogger(__name__)

# RRF constant — higher k = less penalty for low ranks (60 is the standard)
RRF_K = 60
SCORE_THRESHOLD = 0.01


def _tokenize(text: str) -> list[str]:
    """Simple whitespace + lowercase tokenizer for BM25."""
    return text.lower().split()


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]], k: int = RRF_K
) -> dict[str, float]:
    """
    Merge multiple ranked lists of document IDs using RRF.
    Returns a dict: {doc_id: rrf_score}, higher is better.
    """
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, doc_id in enumerate(ranked, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return scores


def retrieve_chunks_hybrid(
    question: str,
    all_chunks: list[dict],          # full corpus from vectorstore (text + metadata + id)
    doc_id: str | None = None,
    top_k: int = 5,
    bm25_weight: float = 0.4,        # relative weight of BM25 in final merge
    dense_weight: float = 0.6,
) -> list[dict]:
    """
    Hybrid retrieval pipeline:

    1. BM25 over the corpus → ranked list of chunk IDs
    2. Dense (ChromaDB cosine) → ranked list of chunk IDs
    3. Reciprocal Rank Fusion → merged score
    4. Return top_k chunks sorted by RRF score

    Args:
        question    : user query string
        all_chunks  : pre-fetched corpus [{id, text, metadata}] (avoids re-fetching)
        doc_id      : optional filter to a single document
        top_k       : number of chunks to return
        bm25_weight : weight multiplier for BM25 RRF scores
        dense_weight: weight multiplier for dense RRF scores

    Returns:
        list of chunk dicts with hybrid_score, bm25_rank, dense_rank fields
    """
    if not all_chunks:
        logger.warning("Hybrid retriever: empty corpus")
        return []

    # ── Filter corpus by doc_id if requested ──────────────────────────────────
    corpus = (
        [c for c in all_chunks if c["metadata"].get("doc_id") == doc_id]
        if doc_id
        else all_chunks
    )

    if not corpus:
        return []

    corpus_texts = [c["text"] for c in corpus]
    corpus_ids = [c["id"] for c in corpus]
    chunk_by_id = {c["id"]: c for c in corpus}

    # ── Step 1: BM25 sparse retrieval ─────────────────────────────────────────
    tokenized_corpus = [_tokenize(t) for t in corpus_texts]
    bm25 = BM25Okapi(tokenized_corpus)
    bm25_scores = bm25.get_scores(_tokenize(question))

    # Sort by score descending → ranked list of IDs
    bm25_ranked = [
        corpus_ids[i]
        for i in sorted(range(len(bm25_scores)), key=lambda x: bm25_scores[x], reverse=True)
    ]

    logger.info(f"BM25: top doc score={bm25_scores[bm25_ranked.index(bm25_ranked[0])]:.4f}")

    # ── Step 2: Dense semantic retrieval ──────────────────────────────────────
    query_emb = get_query_embedding(question)
    dense_results = query_collection(query_emb, doc_id=doc_id, n_results=min(top_k * 3, len(corpus)))

    dense_ranked: list[str] = []
    dense_scores_map: dict[str, float] = {}

    if dense_results["documents"] and dense_results["documents"][0]:
        # ChromaDB doesn't return IDs by default via query — we match by text
        # We rely on vectorstore returning IDs in include list
        for text, meta, dist in zip(
            dense_results["documents"][0],
            dense_results["metadatas"][0],
            dense_results["distances"][0],
        ):
            # Match text back to corpus ID
            for cid, chunk in chunk_by_id.items():
                if chunk["text"] == text and chunk["metadata"].get("doc_id") == meta.get("doc_id"):
                    dense_ranked.append(cid)
                    dense_scores_map[cid] = 1.0 - dist
                    break

    # ── Step 3: RRF Fusion ────────────────────────────────────────────────────
    bm25_rrf = reciprocal_rank_fusion([bm25_ranked])
    dense_rrf = reciprocal_rank_fusion([dense_ranked])

    # Weighted combine
    all_ids = set(bm25_rrf) | set(dense_rrf)
    final_scores: dict[str, float] = {}
    for cid in all_ids:
        final_scores[cid] = (
            bm25_weight * bm25_rrf.get(cid, 0.0)
            + dense_weight * dense_rrf.get(cid, 0.0)
        )

    # Sort by hybrid score
    sorted_ids = sorted(final_scores, key=final_scores.__getitem__, reverse=True)[:top_k]

    results = []
    for rank, cid in enumerate(sorted_ids, 1):
        if cid not in chunk_by_id:
            continue
        chunk = chunk_by_id[cid].copy()
        chunk["score"] = final_scores[cid]
        chunk["hybrid_score"] = final_scores[cid]
        chunk["bm25_rank"] = bm25_ranked.index(cid) + 1 if cid in bm25_ranked else len(corpus)
        chunk["dense_rank"] = dense_ranked.index(cid) + 1 if cid in dense_ranked else len(corpus)
        chunk["dense_score"] = dense_scores_map.get(cid, 0.0)
        results.append(chunk)

    logger.info(
        f"Hybrid retrieval: {len(results)} chunks | "
        f"top hybrid_score={results[0]['hybrid_score']:.4f}" if results else "no results"
    )
    return results
