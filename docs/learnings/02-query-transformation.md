# Query Transformation: HyDE & Step-Back Prompting

## The Vocabulary Mismatch Problem

The fundamental challenge in information retrieval is that users don't write
queries the same way documents are written.

User query: **"Why do planes fly?"**  
Document text: **"Aircraft achieve lift through Bernoulli's principle..."**

The embedding space brings these closer than BM25 would, but there's still a gap.
Query transformation closes this gap by rewriting the query before retrieval.

---

## HyDE: Hypothetical Document Embeddings

**Paper**: [Precise Zero-Shot Dense Retrieval without Relevance Labels (Gao et al., 2022)](https://arxiv.org/abs/2212.10496)

### Core Idea

Instead of embedding the short query (which has low information density),
generate a *hypothetical answer* to the query, then embed THAT and search.

```
Query: "What causes transformer attention to be quadratic?"
         ↓ (LLM generates)
Hypothetical: "Transformer attention has quadratic complexity O(n²) because
               each token attends to every other token in the sequence,
               requiring n² attention score computations for a sequence of n tokens."
         ↓ (embed hypothetical)
Search: finds chunks about attention complexity, O(n²), quadratic scaling
```

### Why It Works

The hypothetical document:
1. **Longer = richer embedding signal** — more words → more semantic dimensions covered
2. **Written in document style** — matches how the actual answer is phrased in source docs
3. **Explicitly names related concepts** — bridges vocabulary gap

### Tradeoffs

| Pro | Con |
|-----|-----|
| +10-20% retrieval recall on complex questions | Extra LLM call per query (~1-2s latency) |
| Works zero-shot (no training data needed) | Hallucinated hypothesis can hurt if wildly wrong |
| Best for technical, factual questions | Overkill for simple keyword queries |

---

## Step-Back Prompting

**Paper**: [Take a Step Back: Evoking Reasoning via Abstraction in LLMs (Zheng et al., 2023)](https://arxiv.org/abs/2310.06117)

### Core Idea

Narrow questions often fail to retrieve the *context section* they need.
Step-Back rewrites the question to be more general, finding the right section first.

```
Specific: "What is Sachin Tendulkar's batting average in ODIs against Australia?"
Step-Back: "What are a cricket player's career batting statistics?"

Specific: "What caused the 2008 Lehman Brothers bankruptcy?"
Step-Back: "What factors lead to major financial institution failures?"
```

### Why It Works

Documents are structured around *concepts*, not specific facts.
The specific answer is nested inside a broader section. Finding that section first
gives the LLM the full context to then extract the specific fact.

### Implementation

```python
STEP_BACK_SYSTEM = """Given a specific question, rewrite it as a broader question 
that would help find the relevant document section. Return ONLY the rewritten question."""

broader = llm(f"Specific question: {question}")
retrieve(broader)  # find the right section
generate(question, retrieved_chunks)  # answer the original specific question
```

### When to Use

- Questions with very specific entities (names, dates, numbers)
- "How much" / "When exactly" / "Who specifically" questions
- When dense retrieval misses the relevant section

---

## Multi-Query (Query Expansion)

Generate N paraphrases, retrieve for each, deduplicate, merge.

```
Query: "How does attention work in transformers?"
Paraphrase 1: "Explain the self-attention mechanism"
Paraphrase 2: "What is the role of attention heads?"
Paraphrase 3: "How do transformers process sequential data?"
```

Union of retrieved sets → wider coverage → higher recall.
Tradeoff: 3x the retrieval calls, potential noise from irrelevant paraphrases.

---

## Choosing the Right Mode

```
query_mode = "raw"         → Fast, no extra LLM call
query_mode = "hyde"        → Complex/technical questions, +recall
query_mode = "step_back"   → Specific/narrow questions, +section finding
query_mode = "multi_query" → Ambiguous queries, +coverage
```

## References

- [HyDE Paper — Gao et al. 2022](https://arxiv.org/abs/2212.10496)
- [Step-Back Prompting — Zheng et al. 2023](https://arxiv.org/abs/2310.06117)
