"""
retrieval/retriever.py — The query-time pipeline.
embed query → search ChromaDB → return ranked chunks.
This is the seam between "finding" and "answering."
"""

from typing import List
from embeddings.embedder import embed_query
from vectorstore.store import search, SearchResult
from config import settings


def retrieve(query: str, top_k: int = None) -> List[SearchResult]:
    """
    Main retrieval function.
    1. Embed the query using same model as ingestion
    2. Semantic search in ChromaDB
    3. Return ranked results with scores

    Args:
        query: Natural language search query
        top_k: Override default from config

    Returns:
        List of SearchResult sorted by relevance (highest first)
    """
    query_vec = embed_query(query)
    results = search(query_vec, top_k=top_k or settings.top_k)

    # Filter out very low relevance results (noise threshold)
    filtered = [r for r in results if r.score > 0.3]

    if not filtered:
        print(f"[retriever] No relevant results for: '{query}' (all below threshold)")

    return filtered


def format_context(results: List[SearchResult]) -> str:
    """
    Format retrieved chunks into a context string for the LLM prompt.
    Includes source attribution so Claude can cite sources.
    """
    if not results:
        return "No relevant context found."

    parts = []
    for i, r in enumerate(results, 1):
        source = r.metadata.get("source", "Unknown")
        title = r.metadata.get("title", "")
        parts.append(
            f"[{i}] Source: {source}\n"
            f"Title: {title}\n"
            f"Relevance: {r.score:.2f}\n"
            f"{r.text}"
        )

    return "\n\n---\n\n".join(parts)
