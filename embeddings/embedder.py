"""
embeddings/embedder.py — Local embeddings via sentence-transformers.
Interface is: List[str] → List[List[float]]
Swap to OpenAI by changing embed() only — nothing else changes.
"""

from typing import List
from functools import lru_cache
from sentence_transformers import SentenceTransformer
from config import settings


@lru_cache(maxsize=1)
def _load_model() -> SentenceTransformer:
    """
    Load model once, cache it.
    all-MiniLM-L6-v2: 384 dims, fast, great for semantic search.
    Upgrade path: 'all-mpnet-base-v2' (768 dims, slower, better quality)
    """
    print(f"[embedder] Loading model: {settings.embedding_model}")
    return SentenceTransformer(
        settings.embedding_model,
        device=settings.embedding_device
    )


def embed(texts: List[str]) -> List[List[float]]:
    """
    Embed a batch of texts.
    Returns a list of float vectors (one per input text).

    To swap to OpenAI later:
        from openai import OpenAI
        client = OpenAI()
        resp = client.embeddings.create(model="text-embedding-3-small", input=texts)
        return [r.embedding for r in resp.data]
    """
    model = _load_model()
    # normalize_embeddings=True → cosine similarity works as dot product
    vectors = model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=len(texts) > 50
    )
    return vectors.tolist()


def embed_query(query: str) -> List[float]:
    """Single query embedding — used at retrieval time."""
    return embed([query])[0]
