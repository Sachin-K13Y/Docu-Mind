"""
chunking_benchmark.py — Chunking Strategy Benchmarking

Strategies Compared:
--------------------
1. Word-level (current baseline)
   Split on whitespace, fixed window, word overlap.
   Simple and fast. Loses sentence boundaries.

2. Sentence-level
   Split on sentence boundaries (NLTK/regex).
   Preserves semantic units. Variable chunk size.

3. Semantic (embedding similarity)
   Merge sentences until semantic drift detected.
   Best at preserving coherent topics. Slowest.

4. Recursive character (LangChain-style)
   Try splitting on paragraph → sentence → word → char.
   Balances structure preservation with size control.

Metrics:
--------
- avg_chunk_size     : mean word count per chunk
- size_std_dev       : standard deviation (consistency)
- avg_overlap_pct    : how much content is duplicated
- estimated_tokens   : rough token count (words * 1.3)
- semantic_coherence : avg cosine similarity of adjacent chunks (higher = coherent)
"""

import logging
import re
import statistics
from rag.embeddings import get_embeddings
import numpy as np

logger = logging.getLogger(__name__)


# ── Strategy 1: Word-level (baseline) ─────────────────────────────────────────

def chunk_word_level(text: str, chunk_size: int = 400, overlap: int = 60) -> list[str]:
    """Fixed word-window chunking with overlap."""
    words = text.split()
    chunks, start = [], 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start += chunk_size - overlap
    return chunks


# ── Strategy 2: Sentence-level ────────────────────────────────────────────────

SENTENCE_PATTERN = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def chunk_sentence_level(text: str, max_sentences: int = 8, overlap_sentences: int = 2) -> list[str]:
    """Group sentences into chunks, with sentence-level overlap."""
    # Split on sentence boundaries
    sentences = SENTENCE_PATTERN.split(text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]

    if not sentences:
        return [text]

    chunks, i = [], 0
    while i < len(sentences):
        end = min(i + max_sentences, len(sentences))
        chunk = " ".join(sentences[i:end])
        chunks.append(chunk)
        if end == len(sentences):
            break
        i += max_sentences - overlap_sentences
    return chunks


# ── Strategy 3: Recursive character ───────────────────────────────────────────

def chunk_recursive(
    text: str,
    chunk_size: int = 1800,  # chars
    overlap: int = 200,
    separators: list[str] | None = None,
) -> list[str]:
    """
    Recursively try splitting on: paragraphs → sentences → words → chars.
    Similar to LangChain's RecursiveCharacterTextSplitter.
    """
    if separators is None:
        separators = ["\n\n", "\n", ". ", " ", ""]

    def _split(text: str, sep_idx: int) -> list[str]:
        if len(text) <= chunk_size or sep_idx >= len(separators):
            return [text]

        sep = separators[sep_idx]
        parts = text.split(sep) if sep else list(text)
        parts = [p for p in parts if p.strip()]

        chunks, current = [], ""
        for part in parts:
            candidate = current + (sep if current else "") + part
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                if len(part) > chunk_size:
                    chunks.extend(_split(part, sep_idx + 1))
                    current = ""
                else:
                    current = part
        if current:
            chunks.append(current)

        # Add overlap: prepend last `overlap` chars of prev chunk to next
        if overlap > 0 and len(chunks) > 1:
            overlapped = [chunks[0]]
            for i in range(1, len(chunks)):
                tail = chunks[i - 1][-overlap:]
                overlapped.append(tail + " " + chunks[i] if tail else chunks[i])
            return overlapped
        return chunks

    return _split(text, 0)


# ── Strategy 4: Semantic chunking ─────────────────────────────────────────────

def chunk_semantic(
    text: str,
    similarity_threshold: float = 0.75,
    max_sentences_per_chunk: int = 12,
) -> list[str]:
    """
    Merge consecutive sentences until semantic similarity drops below threshold.
    Uses embedding cosine similarity to detect topic shifts.
    """
    sentences = SENTENCE_PATTERN.split(text.strip())
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]

    if len(sentences) <= 1:
        return [text]

    # Embed all sentences in one batch
    embeddings = get_embeddings(sentences)
    emb_array = np.array(embeddings)

    chunks = []
    current_group = [sentences[0]]

    for i in range(1, len(sentences)):
        # Cosine similarity between current sentence and last sentence in group
        a = emb_array[i - 1]
        b = emb_array[i]
        cos_sim = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))

        if cos_sim >= similarity_threshold and len(current_group) < max_sentences_per_chunk:
            current_group.append(sentences[i])
        else:
            chunks.append(" ".join(current_group))
            current_group = [sentences[i]]

    if current_group:
        chunks.append(" ".join(current_group))

    return chunks


# ── Metrics Computation ────────────────────────────────────────────────────────

def _compute_metrics(strategy_name: str, chunks: list[str], original_text: str) -> dict:
    """Compute quality metrics for a set of chunks."""
    if not chunks:
        return {}

    word_counts = [len(c.split()) for c in chunks]
    char_counts = [len(c) for c in chunks]

    # Semantic coherence: avg cosine similarity between adjacent chunks
    coherence = 0.0
    if len(chunks) > 1:
        embeddings = get_embeddings(chunks)
        emb = np.array(embeddings)
        sims = []
        for i in range(len(emb) - 1):
            a, b = emb[i], emb[i + 1]
            cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))
            sims.append(cos)
        coherence = statistics.mean(sims)

    # Overlap estimation: total words in chunks vs original
    total_chunk_words = sum(word_counts)
    original_words = len(original_text.split())
    overlap_pct = max(0.0, (total_chunk_words - original_words) / original_words * 100)

    return {
        "strategy": strategy_name,
        "num_chunks": len(chunks),
        "avg_chunk_words": round(statistics.mean(word_counts), 1),
        "std_chunk_words": round(statistics.stdev(word_counts) if len(word_counts) > 1 else 0.0, 1),
        "min_chunk_words": min(word_counts),
        "max_chunk_words": max(word_counts),
        "avg_chunk_chars": round(statistics.mean(char_counts), 1),
        "estimated_tokens": round(statistics.mean(char_counts) / 4, 0),
        "overlap_pct": round(overlap_pct, 1),
        "semantic_coherence": round(coherence, 4),
        "total_chunks_coverage_pct": round(total_chunk_words / original_words * 100, 1) if original_words else 0,
    }


def benchmark_chunking_strategies(text: str) -> list[dict]:
    """
    Run all 4 chunking strategies on a text and return comparative metrics.

    Args:
        text : input text to chunk (typically one page or document section)

    Returns:
        list of metric dicts, one per strategy
    """
    logger.info(f"Benchmarking chunking strategies on {len(text.split())} word text")

    results = []

    strategies = [
        ("word_level_400w", lambda t: chunk_word_level(t, chunk_size=400, overlap=60)),
        ("sentence_level_8s", lambda t: chunk_sentence_level(t, max_sentences=8, overlap_sentences=2)),
        ("recursive_char_1800c", lambda t: chunk_recursive(t, chunk_size=1800, overlap=200)),
        ("semantic_similarity", lambda t: chunk_semantic(t, similarity_threshold=0.75)),
    ]

    for name, fn in strategies:
        try:
            logger.info(f"  Running strategy: {name}")
            chunks = fn(text)
            metrics = _compute_metrics(name, chunks, text)
            metrics["sample_chunks"] = [c[:150] + "..." for c in chunks[:2]]  # for display
            results.append(metrics)
        except Exception as e:
            logger.error(f"Strategy {name} failed: {e}")
            results.append({"strategy": name, "error": str(e)})

    return results
