"""
query_transformer.py — HyDE & Step-Back Query Transformation

Why Query Transformation?
-------------------------
Raw user queries are short and ambiguous. Transforming them before embedding
dramatically improves retrieval quality:

HyDE (Hypothetical Document Embeddings) — Gao et al., 2022
  Problem: "What is transformer attention?" as a query is 4 words.
           A paragraph *explaining* transformer attention has much higher
           semantic density. Embedding the hypothetical answer and searching
           with THAT embedding finds real answer-bearing chunks far better.
  Works best: factual questions, technical docs

Step-Back Prompting — Zheng et al., 2023
  Problem: "What is the salary of a senior SWE at Google?" is too specific.
           The doc might have "Google compensation bands" as a broader section.
  Solution: Rewrite to more general → "What are tech company compensation structures?"
  Works best: narrow/specific questions, structured documents

Multi-Query
  Generate N paraphrases of the query, retrieve for each, deduplicate.
  Works best: ambiguous queries
"""

import logging
import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)
_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
_MODEL = "llama-3.1-8b-instant"


def _call_llm(system: str, user: str, max_tokens: int = 512) -> str:
    """Helper: single LLM call, returns stripped text."""
    resp = _client.chat.completions.create(
        model=_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0.3,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content.strip()


# ── HyDE ─────────────────────────────────────────────────────────────────────

HYDE_SYSTEM = """You are a technical document writer. Given a question, write a SHORT (3-5 sentence) 
hypothetical document passage that would perfectly answer this question. 
Write in a factual, authoritative tone as if it's from a reference document.
Do NOT say "here is" or "this passage" — just write the answer passage directly."""


def hyde_transform(question: str) -> str:
    """
    Generate a hypothetical answer document for the question.
    Returns the hypothetical passage (to be embedded instead of the query).
    """
    logger.info(f"HyDE: generating hypothetical doc for: {question[:60]}")
    hypothesis = _call_llm(HYDE_SYSTEM, question, max_tokens=256)
    logger.info(f"HyDE hypothesis (first 100 chars): {hypothesis[:100]}")
    return hypothesis


# ── Step-Back ─────────────────────────────────────────────────────────────────

STEP_BACK_SYSTEM = """You are a query reformulation expert. Given a specific question, 
rewrite it as a more general, broader question that would help find the relevant section 
in a document. The broader question should still be answerable from the same document.

Rules:
- Return ONLY the rewritten question, nothing else
- Make it 1 sentence
- Remove very specific details (names, numbers) and keep the concept
- Do not ask a completely different question"""


def step_back_transform(question: str) -> str:
    """
    Rewrite the query to a broader, more general version.
    Returns the step-back query.
    """
    logger.info(f"Step-Back: transforming query: {question[:60]}")
    broader = _call_llm(STEP_BACK_SYSTEM, f"Specific question: {question}", max_tokens=128)
    logger.info(f"Step-Back result: {broader}")
    return broader


# ── Multi-Query ────────────────────────────────────────────────────────────────

MULTI_QUERY_SYSTEM = """Generate {n} different phrasings of the following question for document retrieval.
Each phrasing should capture a slightly different angle or use different vocabulary.
Return ONLY the {n} questions, one per line, no numbering or bullets."""


def multi_query_transform(question: str, n: int = 3) -> list[str]:
    """
    Generate N paraphrases of the original question.
    Returns list of query strings (including the original).
    """
    system = MULTI_QUERY_SYSTEM.format(n=n)
    logger.info(f"Multi-Query: generating {n} paraphrases")
    result = _call_llm(system, question, max_tokens=256)
    variants = [q.strip() for q in result.split("\n") if q.strip()][:n]
    all_queries = [question] + variants
    logger.info(f"Multi-Query variants: {variants}")
    return all_queries


# ── Unified Entry Point ────────────────────────────────────────────────────────

def transform_query(question: str, mode: str) -> dict:
    """
    Transform a query according to the selected mode.

    Args:
        question : original user query
        mode     : "raw" | "hyde" | "step_back" | "multi_query"

    Returns:
        dict with:
            primary_query    : str  — query to embed for retrieval
            original_query   : str  — original (always preserved)
            mode             : str  — which mode was used
            extra_queries    : list — for multi_query only
            transformation   : str  — human-readable explanation of what happened
    """
    if mode == "hyde":
        hypothesis = hyde_transform(question)
        return {
            "primary_query": hypothesis,
            "original_query": question,
            "mode": "hyde",
            "extra_queries": [],
            "transformation": f"HyDE: searching with hypothetical answer embedding instead of raw query",
        }

    elif mode == "step_back":
        broader = step_back_transform(question)
        return {
            "primary_query": broader,
            "original_query": question,
            "mode": "step_back",
            "extra_queries": [],
            "transformation": f"Step-Back: '{question}' → '{broader}'",
        }

    elif mode == "multi_query":
        all_queries = multi_query_transform(question)
        return {
            "primary_query": question,
            "original_query": question,
            "mode": "multi_query",
            "extra_queries": all_queries[1:],
            "transformation": f"Multi-Query: generated {len(all_queries)-1} additional phrasings",
        }

    else:  # raw / default
        return {
            "primary_query": question,
            "original_query": question,
            "mode": "raw",
            "extra_queries": [],
            "transformation": "No transformation applied",
        }
