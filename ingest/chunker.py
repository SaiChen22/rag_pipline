"""
ingest/chunker.py — Splits raw text into overlapping chunks.
Uses RecursiveCharacterTextSplitter logic (no LangChain dependency).
Each chunk carries metadata so you can always trace back to the source.
"""

from dataclasses import dataclass, field
from typing import List
from config import settings


@dataclass
class Chunk:
    """A single embeddable unit of text with full provenance."""
    text: str
    chunk_id: str          # "{url_hash}_{chunk_index}"
    metadata: dict = field(default_factory=dict)  # source, title, chunk_index


def _split_text(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    """
    Recursive character splitter.
    Priority: paragraph → sentence → word → character boundaries.
    This preserves semantic coherence better than hard cuts.
    """
    separators = ["\n\n", "\n", ". ", " ", ""]

    def split_with_sep(text: str, sep: str) -> List[str]:
        parts = text.split(sep)
        chunks, current = [], ""
        for part in parts:
            candidate = current + (sep if current else "") + part
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current.strip())
                current = part
        if current:
            chunks.append(current.strip())
        return chunks

    # Try each separator until chunks are small enough
    chunks = [text]
    for sep in separators:
        if all(len(c) <= chunk_size for c in chunks):
            break
        new_chunks = []
        for chunk in chunks:
            if len(chunk) > chunk_size:
                new_chunks.extend(split_with_sep(chunk, sep))
            else:
                new_chunks.append(chunk)
        chunks = new_chunks

    # Add overlap: prepend tail of previous chunk to each chunk
    if chunk_overlap > 0 and len(chunks) > 1:
        overlapped = [chunks[0]]
        for i in range(1, len(chunks)):
            prev_tail = chunks[i - 1][-chunk_overlap:]
            overlapped.append(prev_tail + " " + chunks[i])
        return overlapped

    return chunks


def chunk_page(url: str, title: str, content: str, base_metadata: dict) -> List[Chunk]:
    """
    Chunk a single crawled page into embeddable Chunk objects.
    Each chunk inherits the page's metadata + its own index.
    """
    import hashlib
    url_hash = hashlib.md5(url.encode()).hexdigest()[:8]

    raw_chunks = _split_text(
        content,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    chunks = []
    for i, text in enumerate(raw_chunks):
        if len(text.strip()) < 30:      # skip near-empty chunks
            continue
        chunks.append(Chunk(
            text=text.strip(),
            chunk_id=f"{url_hash}_{i}",
            metadata={
                **base_metadata,
                "chunk_index": i,
                "chunk_total": len(raw_chunks),
            }
        ))

    print(f"[chunker] {url} → {len(chunks)} chunks")
    return chunks
