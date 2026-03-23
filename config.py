"""
config.py — Single source of truth for all settings.
Swap models, DBs, or chunk sizes here without touching pipeline code.
"""

from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    # ── LLM ─────────────────────────────────────────────────────────────
    anthropic_api_key: str = ""                    # set via env: ANTHROPIC_API_KEY
    claude_model: str = "claude-sonnet-4-5"         # swap to opus/haiku freely
    claude_max_tokens: int = 1024

    # ── Embeddings ───────────────────────────────────────────────────────
    # Free local model — swap to "text-embedding-3-small" + OpenAI client later
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_device: str = "cpu"                  # "cuda" if GPU available

    # ── Vector Store ─────────────────────────────────────────────────────
    chroma_persist_dir: str = "./chroma_db"        # local → swap to Qdrant/Pinecone
    chroma_collection: str = "web_content"

    # ── Chunking ─────────────────────────────────────────────────────────
    chunk_size: int = 512                          # tokens per chunk
    chunk_overlap: int = 64                        # overlap for context continuity

    # ── Retrieval ────────────────────────────────────────────────────────
    top_k: int = 5                                 # chunks returned per query

    # ── Crawling ─────────────────────────────────────────────────────────
    crawl_timeout: int = 30                        # seconds per URL
    crawl_max_depth: int = 1                       # 0 = single page, 1 = follow links

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


# Global singleton — import this everywhere
settings = Settings()
