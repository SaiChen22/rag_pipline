"""
main.py — FastAPI app entry point.
Mounts the RAG router onto your existing app, or runs standalone.

To integrate into your existing app:
    from rag_pipeline.api.routes import router as rag_router
    app.include_router(rag_router)
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from api.routes import router as rag_router

app = FastAPI(
    title="RAG Pipeline API",
    description="Web-indexed semantic search + Q&A via Claude",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # tighten in production
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount the RAG router — all endpoints at /rag/*
app.include_router(rag_router)


@app.get("/health")
async def health():
    from vectorstore.store import get_all_sources
    sources = get_all_sources()
    return {
        "status": "ok",
        "indexed_sources": len(sources)
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
