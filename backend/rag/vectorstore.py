"""
vectorstore.py  —  ChromaDB wrapper (persistent local vector database)

Data is saved to ./chroma_db/ and survives server restarts.
"""

import uuid
import logging
import chromadb

logger = logging.getLogger(__name__)

# ─── Client & Collection ──────────────────────────────────────────────────────

_client = chromadb.PersistentClient(path="./chroma_db")

_collection = _client.get_or_create_collection(
    name="rag_documents",
    metadata={"hnsw:space": "cosine"},  # cosine similarity for text
)


# ─── Write ────────────────────────────────────────────────────────────────────

def add_chunks(
    texts: list[str],
    embeddings: list[list[float]],
    metadata: list[dict],
    doc_id: str,
    filename: str,
) -> None:
    """Store chunks + embeddings in ChromaDB."""
    ids = [str(uuid.uuid4()) for _ in texts]

    logger.info(f"Adding {len(texts)} chunks to ChromaDB")
    logger.debug(f"Sample metadata: {metadata[0] if metadata else 'none'}")

    try:
        _collection.add(
            documents=texts,
            embeddings=embeddings,
            metadatas=metadata,
            ids=ids,
        )
        logger.info(f"Successfully added {len(texts)} chunks. Total in collection: {_collection.count()}")
    except Exception as e:
        logger.error(f"Failed to add chunks: {str(e)}", exc_info=True)
        raise


# ─── Read ─────────────────────────────────────────────────────────────────────

def query_collection(
    query_embedding: list[float],
    doc_id: str | None = None,
    n_results: int = 5,
) -> dict:
    """
    Run a nearest-neighbour search.
    Optionally filter to a specific document via doc_id.
    Guards against requesting more results than chunks stored.
    """
    where_filter = {"doc_id": doc_id} if doc_id else None

    # Clamp n_results to the actual number of stored chunks to avoid ChromaDB errors
    total = _collection.count()
    if total == 0:
        return {"documents": [[]], "metadatas": [[]], "distances": [[]], "ids": [[]]}
    n_results = min(n_results, total)

    results = _collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        where=where_filter,
        include=["documents", "metadatas", "distances"],
    )
    return results


def get_all_chunks(doc_id: str | None = None) -> list[dict]:
    """
    Fetch ALL chunks from the collection (for BM25 corpus building).
    Returns list of {id, text, metadata} dicts.

    Args:
        doc_id : if provided, filter to this document only
    """
    total = _collection.count()
    if total == 0:
        return []

    try:
        result = _collection.get(
            where={"doc_id": doc_id} if doc_id else None,
            include=["documents", "metadatas"],
        )

        chunks = []
        for chunk_id, text, meta in zip(result["ids"], result["documents"], result["metadatas"]):
            chunks.append({
                "id": chunk_id,
                "text": text,
                "metadata": meta,
                "score": 0.0,
            })

        logger.info(f"Fetched {len(chunks)} chunks from ChromaDB (doc_id={doc_id})")
        return chunks

    except Exception as e:
        logger.error(f"Failed to fetch all chunks: {e}")
        return []


def list_documents() -> list[dict]:
    """Return all uploaded documents by reading metadata directly from ChromaDB.
    This survives server restarts unlike an in-memory dict.
    """
    all_meta = _collection.get(include=["metadatas"])["metadatas"]
    seen: dict[str, dict] = {}
    for m in all_meta:
        if m and "doc_id" in m and m["doc_id"] not in seen:
            seen[m["doc_id"]] = {
                "filename": m.get("filename", "unknown"),
                "file_type": m.get("file_type", "pdf"),
            }
    return [{"id": k, "filename": v["filename"], "file_type": v["file_type"]} for k, v in seen.items()]


# ─── Delete ───────────────────────────────────────────────────────────────────

def delete_document(doc_id: str) -> None:
    """Remove all chunks belonging to a document."""
    logger.info(f"Deleting document {doc_id}")
    _collection.delete(where={"doc_id": doc_id})
    logger.info(f"Document deleted. Remaining chunks in collection: {_collection.count()}")
