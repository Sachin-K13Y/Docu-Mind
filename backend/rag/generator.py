"""
generator.py  —  Build a prompt from retrieved chunks and call Groq (free LLM API)

Model: llama3-8b-8192  (fast, free, solid quality)
Get your free key at: https://console.groq.com
"""

import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

SYSTEM_PROMPT = """You are a precise document assistant. Your job is to answer the user's question using ONLY the context chunks provided.

Rules:
- If the answer is in the context, answer clearly and cite the page numbers.
- If the answer is NOT in the context, respond exactly: "I couldn't find this information in the document."
- Never make up facts not present in the context.
- Be concise and structured in your answers.
- When citing pages, format like: (Page 3) or (Pages 3, 7)."""


def _build_context_block(chunks: list[dict]) -> str:
    """Format retrieved chunks into a readable context block."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        page = chunk["metadata"].get("page_num", "?")
        score = chunk["score"]
        parts.append(f"[Chunk {i} | Page {page} | Relevance: {score:.0%}]\n{chunk['text']}")
    return "\n\n" + ("─" * 60 + "\n").join(parts)


def generate_answer(question: str, chunks: list[dict]) -> tuple[str, list[dict]]:
    """
    Send the question + context to Groq's Llama3 and get an answer.

    Returns:
        answer  : str — the LLM's response
        sources : list[dict] — formatted source metadata for the frontend
    """
    context = _build_context_block(chunks)

    user_message = f"""Document context:
{context}

---

Question: {question}

Answer (cite page numbers where relevant):"""

    response = _client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0.1,   # low temp = more factual, less creative
        max_tokens=1024,
    )

    answer = response.choices[0].message.content.strip()

    # Build clean source list for frontend display
    seen_pages = set()
    sources = []
    for chunk in chunks:
        page = chunk["metadata"].get("page_num")
        filename = chunk["metadata"].get("filename", "document")
        key = (filename, page)
        if key not in seen_pages:
            seen_pages.add(key)
            sources.append(
                {
                    "filename": filename,
                    "page": page,
                    "relevance_pct": round(chunk["score"] * 100, 1),
                    "preview": chunk["text"][:120] + "...",
                }
            )

    return answer, sources
