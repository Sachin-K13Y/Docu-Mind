# Cross-Encoder Re-Ranking

## The Two-Stage Retrieval Architecture

Modern RAG systems use a two-stage pipeline:

```
Stage 1: Bi-Encoder (fast, approximate)
  Query → encode → vector search → top 20-50 candidates
  Time: ~10ms

Stage 2: Cross-Encoder (slow, accurate)  ← this module
  (Query, Candidate) pairs → deep re-scoring → top 5
  Time: ~100ms for 20 pairs
```

## Why Bi-Encoders Are Approximate

Bi-encoders encode query and document **independently** then compare embeddings.
The key limitation: the query representation has no knowledge of the document,
and vice versa. Attention cannot flow between them.

```
Bi-encoder:  embed(query) · embed(doc) — no cross-attention
Cross-encoder: concat([query, doc]) → BERT → relevance score
```

## How Cross-Encoders Work

A cross-encoder takes the concatenated (query, passage) pair as input:

```
[CLS] query tokens [SEP] document tokens [SEP]
         ↓ (full transformer layers — all tokens attend to all others)
[CLS] representation → linear layer → relevance logit
```

Every query token can attend to every document token. This allows the model to
detect semantic match, negation, specificity, and other subtle relevance signals.

## Our Model: ms-marco-MiniLM-L-6-v2

| Property | Value |
|----------|-------|
| Architecture | MiniLM-L6 (6 layers, 22M params) |
| Training data | MS MARCO (530k query-passage pairs from Bing search) |
| Output | Unbounded logit (higher = more relevant) |
| Speed | ~10ms per pair on CPU |
| Download size | ~85 MB |

## Empirical Gains (MS MARCO Dev Set)

| System | MRR@10 |
|--------|--------|
| BM25 baseline | 18.4% |
| Dense (bi-encoder) | 32.8% |
| Dense + Cross-Encoder | **39.2%** |
| Hybrid + Cross-Encoder | **41.5%** |

Re-ranking adds **+6-9% MRR@10** over bi-encoder alone with minimal latency cost
(since the re-ranking set is small: 20 candidates, not the whole corpus).

## Implementation Pattern

```python
from sentence_transformers import CrossEncoder

model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# Retrieve 20 candidates cheaply
candidates = dense_retrieve(query, top_k=20)

# Score all (query, passage) pairs at once (batched)
pairs = [(query, c["text"]) for c in candidates]
scores = model.predict(pairs)

# Sort by cross-encoder score, take top 5
reranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)[:5]
```

## When to Enable Re-ranking

| Scenario | Use Re-ranking? |
|----------|----------------|
| High-stakes answers (legal, medical) | ✅ Yes |
| Latency-sensitive (< 200ms SLA) | ❌ No |
| Ambiguous queries | ✅ Yes |
| Short documents (< 5 chunks) | ❌ Unnecessary |
| Production with GPU | ✅ Yes (fast enough) |

## References

- [MS MARCO — Bajaj et al. 2018](https://arxiv.org/abs/1611.09268)
- [Sentence Transformers Cross-Encoders](https://www.sbert.net/docs/cross_encoder/usage/usage.html)
- [Augmented SBERT — Thakur et al. 2021](https://arxiv.org/abs/2010.08240)
