"""
run_eval_suite.py — CI Evaluation Script

Uploads sample documents, runs test queries, evaluates RAG metrics,
and prints a formatted summary table.

Run locally:  python scripts/run_eval_suite.py
Run in CI:    automatically triggered by GitHub Actions
"""

import json
import sys
import time
import httpx
from pathlib import Path

BASE_URL = "http://localhost:8000"

# Minimal test document (embedded as bytes to avoid needing file on disk)
SAMPLE_TEXT = """
Retrieval-Augmented Generation (RAG) is a hybrid architecture that combines
information retrieval with large language model generation. Instead of relying
solely on parametric knowledge stored in model weights, RAG first retrieves
relevant documents from an external knowledge base, then conditions the LLM
generation on those retrieved documents.

The key advantage of RAG is grounding: the model produces answers backed by
verifiable source documents, which dramatically reduces hallucination rates.
In benchmark evaluations, RAG systems consistently outperform pure LLM approaches
on knowledge-intensive tasks by 15-40% on accuracy metrics.

BM25 is a classic sparse retrieval algorithm based on term frequency and inverse
document frequency (TF-IDF). It excels at exact keyword matching but struggles
with semantic equivalents. Dense retrieval, using learned embeddings, captures
semantic similarity but can miss important keywords.

Hybrid search combines BM25 and dense retrieval using Reciprocal Rank Fusion (RRF),
achieving better results than either method alone across BEIR benchmark tasks.
""".strip()

TEST_CASES = [
    {
        "question": "What is RAG and why is it useful?",
        "reference": "RAG combines information retrieval with LLM generation to produce grounded answers backed by source documents, reducing hallucinations.",
    },
    {
        "question": "What is BM25 and what are its limitations?",
        "reference": "BM25 is a sparse retrieval algorithm based on TF-IDF that excels at keyword matching but struggles with semantic equivalents.",
    },
    {
        "question": "How does hybrid search work?",
        "reference": "Hybrid search combines BM25 and dense retrieval using Reciprocal Rank Fusion (RRF), achieving better results than either alone.",
    },
]


def print_table(results: list[dict]) -> None:
    """Print eval results as a formatted table."""
    print("\n" + "=" * 80)
    print("📊 RAG EVALUATION RESULTS")
    print("=" * 80)
    print(f"{'Question':<35} {'Faith':>7} {'Relev':>7} {'Prec':>7} {'Recall':>7} {'Comp':>7}")
    print("-" * 80)

    totals = {"faithfulness": [], "answer_relevancy": [], "context_precision": [], "composite_score": []}

    for r in results:
        m = r.get("metrics", {})
        q = r.get("question", "")[:34]
        print(
            f"{q:<35} "
            f"{m.get('faithfulness', 0):.2f}    "
            f"{m.get('answer_relevancy', 0):.2f}    "
            f"{m.get('context_precision', 0):.2f}    "
            f"{m.get('context_recall', '-'):>6}  "
            f"{m.get('composite_score', 0):.2f}"
        )
        for k in totals:
            if k in m and m[k] is not None:
                totals[k].append(m[k])

    print("-" * 80)
    avg = {k: sum(v) / len(v) if v else 0 for k, v in totals.items()}
    print(
        f"{'AVERAGE':<35} "
        f"{avg['faithfulness']:.2f}    "
        f"{avg['answer_relevancy']:.2f}    "
        f"{avg['context_precision']:.2f}    "
        f"  N/A   "
        f"{avg['composite_score']:.2f}"
    )
    print("=" * 80)
    print(f"\n✅ Composite Score: {avg['composite_score']:.3f} / 1.000")

    # Exit with failure if composite < 0.5
    if avg["composite_score"] < 0.5:
        print("❌ FAIL: Composite score below threshold (0.50)")
        sys.exit(1)
    else:
        print("✅ PASS: Composite score meets threshold")


def main():
    client = httpx.Client(base_url=BASE_URL, timeout=120.0)

    # Health check
    try:
        r = client.get("/health")
        r.raise_for_status()
        print(f"✅ Backend healthy: {r.json()}")
    except Exception as e:
        print(f"❌ Backend not reachable: {e}")
        sys.exit(1)

    # Upload sample document as a text file
    print("\n📄 Uploading sample document...")
    doc_bytes = SAMPLE_TEXT.encode("utf-8")
    r = client.post(
        "/upload",
        files={"file": ("rag_overview.txt", doc_bytes, "text/plain")},
    )
    if r.status_code != 200:
        print(f"❌ Upload failed: {r.text}")
        sys.exit(1)

    doc_id = r.json()["document_id"]
    print(f"✅ Uploaded doc_id={doc_id}, chunks={r.json()['chunks_created']}")

    # Run eval for each test case with both dense and hybrid modes
    eval_results = []

    for i, tc in enumerate(TEST_CASES, 1):
        print(f"\n🔍 Test {i}/{len(TEST_CASES)}: {tc['question'][:60]}")

        for mode in ["dense", "hybrid"]:
            # Chat
            chat_r = client.post("/chat", json={
                "question": tc["question"],
                "document_id": doc_id,
                "retrieval_mode": mode,
                "query_mode": "raw",
                "rerank": False,
            })
            if chat_r.status_code != 200:
                print(f"  ⚠️ Chat failed ({mode}): {chat_r.text}")
                continue

            chat_data = chat_r.json()
            answer = chat_data["answer"]
            # Reconstruct context_chunks for eval (simplified)
            context_chunks = [{"text": s["preview"]} for s in chat_data.get("sources", [])]

            if not context_chunks:
                print(f"  ⚠️ No sources returned ({mode}), skipping eval")
                continue

            # Evaluate
            eval_r = client.post("/evaluate", json={
                "question": tc["question"],
                "answer": answer,
                "context_chunks": context_chunks,
                "reference_answer": tc["reference"],
                "retrieval_mode": mode,
                "query_mode": "raw",
                "reranked": False,
            })

            if eval_r.status_code == 200:
                result = eval_r.json()
                result["question"] = f"{tc['question'][:30]} ({mode})"
                eval_results.append(result)
                m = result["metrics"]
                print(f"  [{mode}] faith={m['faithfulness']:.2f} relev={m['answer_relevancy']:.2f} comp={m['composite_score']:.2f}")
            else:
                print(f"  ⚠️ Eval failed ({mode}): {eval_r.text}")

            time.sleep(1)  # rate limit

    if eval_results:
        print_table(eval_results)

        # Save to file for CI artifact
        Path("eval_results_ci.json").write_text(json.dumps(eval_results, indent=2))
        print(f"\n💾 Saved {len(eval_results)} eval results to eval_results_ci.json")
    else:
        print("❌ No evaluation results collected")
        sys.exit(1)


if __name__ == "__main__":
    main()
