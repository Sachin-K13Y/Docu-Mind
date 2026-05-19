"""
embeddings.py  —  Sentence-Transformers wrapper (100% free, runs locally)

Model: all-MiniLM-L6-v2
  • 384-dim embeddings
  • Fast (~14k sentences/sec on CPU)
  • Great quality for semantic search
  • Downloaded automatically on first run (~80 MB)
"""

from sentence_transformers import SentenceTransformer

# Singleton — load model once, reuse across requests
_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        print("Loading embedding model (first run only)...")
        _model = SentenceTransformer("all-MiniLM-L6-v2")
        print("Embedding model ready.")
    return _model


def get_embeddings(texts: list[str]) -> list[list[float]]:
    """
    Generate embeddings for a batch of texts.
    Returns a list of 384-dimensional float vectors.
    """
    model = _get_model()
    embeddings = model.encode(texts, show_progress_bar=False, batch_size=32)
    return embeddings.tolist()


def get_query_embedding(query: str) -> list[float]:
    """
    Generate a single embedding for a user query.
    """
    model = _get_model()
    embedding = model.encode([query])
    return embedding[0].tolist()
