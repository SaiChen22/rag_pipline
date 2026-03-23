"""
vectorstore/store.py — ChromaDB wrapper.
Handles upsert, query, and delete with a clean interface.
Swap to Qdrant/Pinecone by reimplementing this file's 4 functions only.
"""

from typing import List, Dict, Any
from dataclasses import dataclass
from functools import lru_cache

import chromadb
from chromadb.config import Settings as ChromaSettings

from config import settings
from ingest.chunker import Chunk


@dataclass
class SearchResult:
    """One retrieval result with text + provenance."""
    chunk_id: str
    text: str
    score: float          # cosine similarity (higher = more relevant)
    metadata: dict


@lru_cache(maxsize=1)
def _get_collection():
    """
    Initialize ChromaDB with local persistence.
    Cached — only created once per process.

    To swap to Qdrant:
        from qdrant_client import QdrantClient
        client = QdrantClient(url="http://localhost:6333")
        # implement add/query/delete against Qdrant collections
    """
    client = chromadb.PersistentClient(
        path=settings.chroma_persist_dir,
        settings=ChromaSettings(anonymized_telemetry=False)
    )
    collection = client.get_or_create_collection(
        name=settings.chroma_collection,
        # Cosine distance (ChromaDB uses distance, not similarity — we flip later)
        metadata={"hnsw:space": "cosine"}
    )
    print(f"[vectorstore] Collection '{settings.chroma_collection}' ready "
          f"({collection.count()} docs)")
    return collection


def upsert_chunks(chunks: List[Chunk], embeddings: List[List[float]]) -> None:
    """
    Store chunks + their embeddings in ChromaDB.
    Uses upsert — safe to re-ingest the same URL without duplicates.
    """
    collection = _get_collection()

    collection.upsert(
        ids=[c.chunk_id for c in chunks],
        embeddings=embeddings,
        documents=[c.text for c in chunks],
        metadatas=[c.metadata for c in chunks],
    )
    print(f"[vectorstore] Upserted {len(chunks)} chunks")


def search(query_embedding: List[float], top_k: int = None) -> List[SearchResult]:
    """
    Semantic search: returns top_k most relevant chunks.
    ChromaDB returns distance (0=identical, 2=opposite) → convert to similarity.
    """
    collection = _get_collection()
    k = top_k or settings.top_k

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(k, collection.count() or 1),
        include=["documents", "metadatas", "distances"]
    )

    search_results = []
    for i, (doc, meta, dist) in enumerate(zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    )):
        similarity = 1 - (dist / 2)  # convert cosine distance → similarity [0,1]
        search_results.append(SearchResult(
            chunk_id=results["ids"][0][i],
            text=doc,
            score=round(similarity, 4),
            metadata=meta,
        ))

    return search_results


def delete_by_source(url: str) -> int:
    """Remove all chunks from a given URL. Useful for re-crawling."""
    collection = _get_collection()
    results = collection.get(where={"source": url})
    ids = results["ids"]
    if ids:
        collection.delete(ids=ids)
        print(f"[vectorstore] Deleted {len(ids)} chunks for: {url}")
    return len(ids)


def get_all_sources() -> List[str]:
    """Return list of all unique URLs currently indexed."""
    collection = _get_collection()
    if collection.count() == 0:
        return []
    results = collection.get(include=["metadatas"])
    sources = {m.get("source", "") for m in results["metadatas"]}
    return sorted(s for s in sources if s)
