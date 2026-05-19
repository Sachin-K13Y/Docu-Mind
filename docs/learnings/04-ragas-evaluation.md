# RAGAS Evaluation: Measuring RAG System Quality

## Why Evaluation Is Critical

RAG systems have two failure modes that are hard to detect without metrics:
1. **Hallucination**: LLM makes up facts not in the retrieved context
2. **Retrieval miss**: The right chunks aren't retrieved, so the LLM lacks context

Without a systematic eval framework, you're flying blind. RAGAS provides a
reference-free (no ground truth labels required for most metrics) evaluation suite.

**Paper**: [RAGAS: Automated Evaluation of Retrieval Augmented Generation (Es et al., 2023)](https://arxiv.org/abs/2309.15217)

---

## Metric 1: Faithfulness (Anti-Hallucination)

**What it measures**: Is every claim in the answer derivable from the context?

**Approach**: LLM-as-judge. The judge receives the answer and context, and
scores how many claims in the answer are explicitly supported.

```
Score = |supported_claims| / |total_claims_in_answer|
```

**Example:**
- Answer: "RAG reduces hallucinations by 30% and was invented at Google."
- Context: "RAG reduces hallucinations significantly."
- "30%" is not in context → score = 0.5 (half claims supported)

**High faithfulness** = low hallucination. Target: > 0.8

---

## Metric 2: Answer Relevancy

**What it measures**: Does the answer actually address what was asked?

**Approach**: The judge receives question + answer and scores directness and completeness.

Can fail independently of faithfulness:
- Answer: "The document discusses many topics including X, Y, Z" — faithful but irrelevant
- Answer: "The sky is blue because of Rayleigh scattering" (unrelated question) — irrelevant

**High relevancy** = focused, on-topic answers. Target: > 0.85

---

## Metric 3: Context Precision

**What it measures**: Of the retrieved chunks, what fraction are actually useful?

**Analogy**: A search engine returning 10 results — precision@10 = relevant results / 10

Low precision means the retriever is pulling in noise, which wastes LLM context
window and can confuse the model.

**Approach**: Judge reviews each chunk against the question, estimates relevance fraction.

**High precision** = efficient retrieval, less noise. Target: > 0.7

---

## Metric 4: Context Recall

**What it measures**: Does the retrieved context cover all the key facts needed?

**Requires**: A reference answer (ground truth).

**Approach**: Judge compares key facts in the reference answer against what's
present in the retrieved context.

```
Recall = |key_facts_found_in_context| / |key_facts_in_reference|
```

**High recall** = the right chunks are retrieved. Target: > 0.75

---

## Composite Score

```
Composite = mean(faithfulness, answer_relevancy, context_precision, [context_recall])
```

We track composite over time to detect regressions when changing:
- Embedding models
- Chunking strategies  
- Retrieval parameters
- Re-ranking thresholds

---

## LLM-as-Judge Validity

Using an LLM to judge LLM outputs sounds circular. But studies show:
- GPT-4 as judge correlates with human judgments at r=0.87 (Zheng et al., 2023)
- Smaller models (Llama 3 8B) achieve r=0.72-0.80 for clear binary judgments
- Zero-shot LLM eval is reliable for faithfulness (clear yes/no per claim)
- It's less reliable for nuanced quality judgments (creativity, style)

Our metrics are mostly factual/binary (is this claim supported? is this chunk relevant?),
making them well-suited for LLM-as-judge.

---

## Evaluation Dashboard

The `/eval-history` endpoint returns all stored evaluations. The frontend
`/eval` page visualizes:
- Time series of composite score (catch regressions)
- Per-metric breakdown (understand failure modes)
- Mode comparison (dense vs hybrid, raw vs HyDE)
- Top failing questions (to guide improvements)

## References

- [RAGAS Paper — Es et al. 2023](https://arxiv.org/abs/2309.15217)
- [RAGAS Library](https://docs.ragas.io/)
- [LLM-as-Judge — Zheng et al. 2023](https://arxiv.org/abs/2306.05685)
