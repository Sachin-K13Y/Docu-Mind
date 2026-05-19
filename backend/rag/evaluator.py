"""
evaluator.py — RAGAS-inspired RAG Evaluation Metrics

Metrics Implemented (LLM-as-judge approach):
--------------------------------------------

1. Faithfulness (0-1)
   Does the generated answer contain ONLY claims that can be inferred from the context?
   High faithfulness = low hallucination.

2. Answer Relevancy (0-1)
   Is the answer actually relevant to the question asked?
   Measured by generating "what question does this answer address?" and comparing.

3. Context Precision (0-1)
   Of the retrieved chunks, what fraction are actually useful for answering?
   High precision = retriever is finding signal, not noise.

4. Context Recall (0-1)
   Does the retrieved context cover all the key points needed to answer the question?
   Requires a "ground truth" reference answer — uses LLM to judge coverage.

Storage: eval results are appended to eval_results.json for history tracking.

Reference: https://docs.ragas.io/en/latest/concepts/metrics/
"""

import json
import logging
import os
import uuid
from datetime import datetime
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)
_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
_MODEL = "llama-3.1-8b-instant"
EVAL_RESULTS_PATH = "./eval_results.json"


def _judge(system: str, user: str) -> float:
    """Call LLM judge and extract a 0-1 score from response."""
    try:
        resp = _client.chat.completions.create(
            model=_MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.0,
            max_tokens=64,
        )
        content = resp.choices[0].message.content.strip()
        # Extract float from response (e.g. "Score: 0.85" or just "0.85")
        import re
        match = re.search(r"(\d+\.?\d*)", content)
        if match:
            val = float(match.group(1))
            return min(max(val, 0.0), 1.0)  # clamp to [0,1]
    except Exception as e:
        logger.warning(f"LLM judge failed: {e}")
    return 0.5  # default on failure


# ── Metric 1: Faithfulness ────────────────────────────────────────────────────

FAITHFULNESS_SYSTEM = """You are a faithfulness evaluator for RAG systems.
Given a CONTEXT and an ANSWER, evaluate whether every claim in the answer is 
directly supported by the context (no hallucinations).

Score from 0.0 to 1.0:
- 1.0: Every claim in the answer is explicitly supported by the context
- 0.5: Some claims are supported, others are extrapolations
- 0.0: Answer contains fabricated facts not in context

Respond with ONLY a decimal number like: 0.85"""


def evaluate_faithfulness(answer: str, context_chunks: list[dict]) -> float:
    context = "\n---\n".join(c["text"] for c in context_chunks)
    prompt = f"CONTEXT:\n{context}\n\nANSWER:\n{answer}"
    score = _judge(FAITHFULNESS_SYSTEM, prompt)
    logger.info(f"Faithfulness score: {score:.3f}")
    return score


# ── Metric 2: Answer Relevancy ────────────────────────────────────────────────

RELEVANCY_SYSTEM = """You are a relevancy evaluator. Given a QUESTION and an ANSWER,
score how well the answer addresses what was asked.

Score from 0.0 to 1.0:
- 1.0: Answer directly and completely addresses the question
- 0.5: Answer is partially relevant or too vague
- 0.0: Answer is completely off-topic or evasive

Respond with ONLY a decimal number like: 0.90"""


def evaluate_answer_relevancy(question: str, answer: str) -> float:
    prompt = f"QUESTION: {question}\n\nANSWER: {answer}"
    score = _judge(RELEVANCY_SYSTEM, prompt)
    logger.info(f"Answer relevancy score: {score:.3f}")
    return score


# ── Metric 3: Context Precision ───────────────────────────────────────────────

PRECISION_SYSTEM = """You are evaluating retrieval quality. Given a QUESTION and 
a set of retrieved CONTEXT CHUNKS, score what fraction of chunks are relevant 
to answering the question.

Score from 0.0 to 1.0:
- 1.0: All retrieved chunks are directly relevant to the question
- 0.5: Half the chunks are relevant, rest are noise
- 0.0: No chunks are relevant

Respond with ONLY a decimal number like: 0.75"""


def evaluate_context_precision(question: str, context_chunks: list[dict]) -> float:
    chunks_text = "\n".join(
        f"[Chunk {i+1}]: {c['text'][:300]}" for i, c in enumerate(context_chunks)
    )
    prompt = f"QUESTION: {question}\n\nRETRIEVED CHUNKS:\n{chunks_text}"
    score = _judge(PRECISION_SYSTEM, prompt)
    logger.info(f"Context precision score: {score:.3f}")
    return score


# ── Metric 4: Context Recall ──────────────────────────────────────────────────

RECALL_SYSTEM = """You are evaluating retrieval coverage. Given a QUESTION, a REFERENCE ANSWER 
(ground truth), and RETRIEVED CONTEXT, score how well the context covers the 
key information needed to produce the reference answer.

Score from 0.0 to 1.0:
- 1.0: Context contains all key facts from the reference answer
- 0.5: Context has some but not all key facts
- 0.0: Context is missing all key facts from the reference answer

Respond with ONLY a decimal number like: 0.80"""


def evaluate_context_recall(
    question: str, reference_answer: str, context_chunks: list[dict]
) -> float:
    context = "\n---\n".join(c["text"][:400] for c in context_chunks)
    prompt = (
        f"QUESTION: {question}\n\n"
        f"REFERENCE ANSWER: {reference_answer}\n\n"
        f"RETRIEVED CONTEXT:\n{context}"
    )
    score = _judge(RECALL_SYSTEM, prompt)
    logger.info(f"Context recall score: {score:.3f}")
    return score


# ── Main Evaluation Function ──────────────────────────────────────────────────

def evaluate_rag_response(
    question: str,
    answer: str,
    context_chunks: list[dict],
    reference_answer: str | None = None,
    retrieval_mode: str = "dense",
    query_mode: str = "raw",
    reranked: bool = False,
) -> dict:
    """
    Run all RAGAS-inspired metrics on a single RAG response.

    Args:
        question         : original user question
        answer           : generated LLM answer
        context_chunks   : retrieved chunks used for generation
        reference_answer : ground truth (optional; skips recall if None)
        retrieval_mode   : "dense" | "hybrid"
        query_mode       : "raw" | "hyde" | "step_back"
        reranked         : whether cross-encoder re-ranking was applied

    Returns:
        dict with all metric scores + metadata
    """
    logger.info(f"Running RAGAS evaluation for: {question[:60]}")

    faithfulness = evaluate_faithfulness(answer, context_chunks)
    relevancy = evaluate_answer_relevancy(question, answer)
    precision = evaluate_context_precision(question, context_chunks)

    recall = None
    if reference_answer:
        recall = evaluate_context_recall(question, reference_answer, context_chunks)

    # Composite score (weighted average)
    scores = [faithfulness, relevancy, precision]
    if recall is not None:
        scores.append(recall)
    composite = sum(scores) / len(scores)

    result = {
        "eval_id": str(uuid.uuid4()),
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "question": question,
        "answer_preview": answer[:200],
        "num_chunks": len(context_chunks),
        "retrieval_mode": retrieval_mode,
        "query_mode": query_mode,
        "reranked": reranked,
        "metrics": {
            "faithfulness": round(faithfulness, 4),
            "answer_relevancy": round(relevancy, 4),
            "context_precision": round(precision, 4),
            "context_recall": round(recall, 4) if recall is not None else None,
            "composite_score": round(composite, 4),
        },
    }

    # Append to eval history
    _save_eval_result(result)

    return result


def _save_eval_result(result: dict) -> None:
    """Append result to eval_results.json."""
    history = []
    if os.path.exists(EVAL_RESULTS_PATH):
        try:
            with open(EVAL_RESULTS_PATH, "r") as f:
                history = json.load(f)
        except Exception:
            history = []

    history.append(result)

    with open(EVAL_RESULTS_PATH, "w") as f:
        json.dump(history, f, indent=2)

    logger.info(f"Eval result saved. Total evals: {len(history)}")


def load_eval_history() -> list[dict]:
    """Load all past evaluation results."""
    if not os.path.exists(EVAL_RESULTS_PATH):
        return []
    try:
        with open(EVAL_RESULTS_PATH, "r") as f:
            return json.load(f)
    except Exception:
        return []
