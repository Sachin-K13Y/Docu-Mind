# Hybrid Search: BM25 + Dense Embeddings + Reciprocal Rank Fusion

## The Problem with Pure Dense Retrieval

Dense retrieval (bi-encoders like `all-MiniLM-L6-v2`) projects text into a continuous
vector space where semantically similar texts cluster together. This is powerful for
understanding paraphrase equivalents: "fast car" ↔ "speedy automobile".

**But it fails at:**
- Exact keyword matching: "GPT-4o" vs "GPT-3" (model names, product IDs, codes)
- Rare terms: technical jargon, proper nouns not well-represented in training data
- Acronyms: "RRF" doesn't cluster near "Reciprocal Rank Fusion" in embedding space

## The Problem with Pure BM25

BM25 is a probabilistic bag-of-words model. It scores documents by:
```
BM25(q, d) = Σ IDF(q_i) × TF(q_i, d) × (k1+1) / (TF(q_i, d) + k1 × (1 - b + b × |d|/avgdl))
```

**It fails at:**
- Semantic equivalents: "died" vs "passed away" → completely different BM25 scores
- Vocabulary mismatch: query uses different words than the document
- Context-free: doesn't understand that "bank" means different things in different contexts

## The Solution: Hybrid Search

Combine both ranked lists using **Reciprocal Rank Fusion (RRF)**:

```
RRF_score(d) = Σ_r 1 / (k + rank_r(d))
```

Where:
- `k = 60` is the standard constant that controls the penalty for low ranks
- `rank_r(d)` is the rank of document `d` in ranked list `r`
- We sum over both ranked lists (BM25 and dense)

### Why RRF Works

RRF doesn't require score normalization. BM25 scores are unbounded integers, 
dense scores are cosine similarities in [-1, 1] — they're incomparable. RRF 
only uses the **rank position**, not the actual score, making fusion trivial.

A document ranking #1 in BM25 and #5 in dense gets:
```
1/(60+1) + 1/(60+5) = 0.01639 + 0.01538 = 0.03177
```

A document ranking #3 in BM25 and #3 in dense gets:
```
1/(60+3) + 1/(60+3) = 0.01587 + 0.01587 = 0.03174
```

## Empirical Results (BEIR Benchmark)

| Method | NDCG@10 |
|--------|---------|
| BM25 alone | 43.2% |
| Dense alone | 48.1% |
| **Hybrid (BM25 + Dense + RRF)** | **52.7%** |

Hybrid consistently outperforms either alone by **+5-15% NDCG@10**.

## Our Implementation

```python
# rag/hybrid_retriever.py
from rank_bm25 import BM25Okapi

# 1. BM25 ranking
bm25 = BM25Okapi([tokenize(t) for t in corpus_texts])
bm25_ranked = sorted_by_score(bm25.get_scores(tokenize(query)))

# 2. Dense ranking (ChromaDB cosine)
dense_ranked = chromadb.query(embed(query))

# 3. RRF fusion
rrf_scores = 0.4 * rrf(bm25_ranked) + 0.6 * rrf(dense_ranked)
```

The 0.4/0.6 weighting gives a slight advantage to dense retrieval, which generally
performs better on natural language questions. This can be tuned per domain.

## When to Use Which

| Use Case | Best Method |
|----------|-------------|
| Legal/medical documents with specific terminology | Hybrid |
| General Q&A over conversational text | Dense |
| Code search (function names, method calls) | Hybrid |
| Multi-language documents | Dense |
| Documents with tables, product codes, IDs | Hybrid |

## References

- [Cormack et al. 2009 — Reciprocal Rank Fusion](https://dl.acm.org/doi/10.1145/1571941.1572114)
- [BEIR Benchmark — Thakur et al. 2021](https://arxiv.org/abs/2104.08663)
- [rank-bm25 Python library](https://github.com/dorianbrown/rank_bm25)
