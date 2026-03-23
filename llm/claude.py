"""
llm/claude.py — Anthropic Claude API wrapper.
Takes retrieved context + user query → returns grounded answer.
Model is swappable via config (sonnet/opus/haiku).
"""

from typing import List
import anthropic
from retrieval.retriever import SearchResult
from config import settings

# Lazy client init — only created when first needed
_client: anthropic.Anthropic | None = None


def _get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
    return _client


SYSTEM_PROMPT = """You are a precise research assistant. Answer questions using ONLY \
the provided context passages. 

Rules:
- Cite sources using [1], [2], etc. matching the context numbering
- If the context doesn't contain enough information, say so clearly
- Be concise but complete
- Never make up facts not present in the context"""


def generate_answer(query: str, context_results: List[SearchResult]) -> dict:
    """
    RAG generation step.
    Combines retrieved context with user query → grounded Claude response.

    Returns dict with answer + source metadata for the API response.
    """
    from retrieval.retriever import format_context

    context_str = format_context(context_results)

    user_message = f"""Context passages:
{context_str}

Question: {query}

Answer based on the context above:"""

    client = _get_client()
    response = client.messages.create(
        model=settings.claude_model,
        max_tokens=settings.claude_max_tokens,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}]
    )

    answer_text = response.content[0].text

    # Build source list for structured API response
    sources = []
    seen = set()
    for r in context_results:
        src = r.metadata.get("source", "")
        if src and src not in seen:
            seen.add(src)
            sources.append({
                "url": src,
                "title": r.metadata.get("title", ""),
                "relevance_score": r.score
            })

    return {
        "answer": answer_text,
        "sources": sources,
        "model": settings.claude_model,
        "chunks_used": len(context_results),
    }
