"""
api/routes.py — FastAPI routes for the RAG pipeline.
Three endpoints: ingest URLs, search/ask, and manage sources.
Plugs into your existing FastAPI app via include_router().
"""

from typing import List
from fastapi import APIRouter, HTTPException, BackgroundTasks
from pydantic import BaseModel, HttpUrl

router = APIRouter(prefix="/rag", tags=["RAG"])


# ── Request / Response Models ─────────────────────────────────────────────

class IngestRequest(BaseModel):
    urls: List[str]                         # list of URLs to crawl and index
    force_refresh: bool = False             # re-crawl even if URL already indexed

class IngestResponse(BaseModel):
    ingested: List[str]                     # successfully processed URLs
    failed: List[str]                       # URLs that failed to crawl
    total_chunks: int

class SearchRequest(BaseModel):
    query: str
    top_k: int = 5
    include_answer: bool = True             # False = just return chunks, no LLM call

class ChunkResult(BaseModel):
    text: str
    source: str
    title: str
    score: float

class SearchResponse(BaseModel):
    query: str
    chunks: List[ChunkResult]
    answer: str | None = None               # only if include_answer=True
    sources: List[dict] = []
    model: str | None = None


# ── Ingestion Pipeline ────────────────────────────────────────────────────

async def _ingest_pipeline(urls: List[str], force_refresh: bool) -> dict:
    """
    Full ingestion flow: crawl → chunk → embed → upsert
    Separated from the route so it can run as a background task.
    """
    from ingest.crawler import crawl_urls
    from ingest.chunker import chunk_page
    from embeddings.embedder import embed
    from vectorstore.store import upsert_chunks, delete_by_source

    # If refreshing, remove old data first
    if force_refresh:
        for url in urls:
            delete_by_source(url)

    # 1. Crawl all URLs concurrently
    pages = await crawl_urls(urls)
    crawled_urls = {p.url for p in pages}
    failed = [u for u in urls if u not in crawled_urls]

    # 2. Chunk each page
    all_chunks = []
    for page in pages:
        chunks = chunk_page(
            url=page.url,
            title=page.title,
            content=page.content,
            base_metadata=page.metadata
        )
        all_chunks.extend(chunks)

    if not all_chunks:
        return {"ingested": [], "failed": failed, "total_chunks": 0}

    # 3. Embed all chunks in one batch (efficient)
    texts = [c.text for c in all_chunks]
    embeddings = embed(texts)

    # 4. Upsert into ChromaDB
    upsert_chunks(all_chunks, embeddings)

    return {
        "ingested": list(crawled_urls),
        "failed": failed,
        "total_chunks": len(all_chunks)
    }


@router.post("/ingest", response_model=IngestResponse)
async def ingest_urls(request: IngestRequest):
    """
    Crawl and index a list of URLs.
    Subsequent calls with the same URLs are idempotent (upsert).
    Use force_refresh=true to re-crawl stale content.
    """
    if not request.urls:
        raise HTTPException(status_code=400, detail="No URLs provided")

    result = await _ingest_pipeline(request.urls, request.force_refresh)
    return IngestResponse(**result)


# ── Search / Q&A ─────────────────────────────────────────────────────────

@router.post("/search", response_model=SearchResponse)
async def search(request: SearchRequest):
    """
    Semantic search over all indexed content.
    With include_answer=true: returns Claude-generated answer with citations.
    With include_answer=false: returns raw chunks only (faster, no LLM cost).
    """
    from retrieval.retriever import retrieve
    from llm.claude import generate_answer

    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    # Retrieve relevant chunks
    results = retrieve(request.query, top_k=request.top_k)

    # Format chunks for response
    chunks = [
        ChunkResult(
            text=r.text,
            source=r.metadata.get("source", ""),
            title=r.metadata.get("title", ""),
            score=r.score,
        )
        for r in results
    ]

    response = SearchResponse(query=request.query, chunks=chunks)

    # Optionally generate LLM answer
    if request.include_answer and results:
        llm_result = generate_answer(request.query, results)
        response.answer = llm_result["answer"]
        response.sources = llm_result["sources"]
        response.model = llm_result["model"]

    return response


# ── Source Management ─────────────────────────────────────────────────────

@router.get("/sources")
async def list_sources():
    """List all URLs currently indexed in the vector store."""
    from vectorstore.store import get_all_sources
    sources = get_all_sources()
    return {"sources": sources, "count": len(sources)}


@router.delete("/sources")
async def delete_source(url: str):
    """Remove all chunks for a given URL from the vector store."""
    from vectorstore.store import delete_by_source
    count = delete_by_source(url)
    if count == 0:
        raise HTTPException(status_code=404, detail=f"No data found for: {url}")
    return {"deleted_chunks": count, "url": url}
