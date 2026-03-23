"""
ingest/crawler.py — Web page ingestion using crawl4ai.
Returns clean markdown text from any URL.
Swap this module if you add PDF (pypdf) or DB sources later.
"""

import asyncio
from dataclasses import dataclass
from typing import List

from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig, CacheMode
from config import settings


@dataclass
class CrawledPage:
    """Clean container for a single crawled page."""
    url: str
    title: str
    content: str          # cleaned markdown text
    metadata: dict        # source, title, etc. — stored in ChromaDB


async def crawl_url(url: str) -> CrawledPage | None:
    """
    Crawl a single URL and return clean text.
    crawl4ai handles JS rendering, boilerplate removal, markdown conversion.
    """
    browser_cfg = BrowserConfig(headless=True, verbose=False)
    run_cfg = CrawlerRunConfig(
        cache_mode=CacheMode.BYPASS,          # always fresh content
        word_count_threshold=50,              # skip near-empty pages
        excluded_tags=["nav", "footer", "aside", "script", "style"],
        timeout=settings.crawl_timeout * 1000  # ms
    )

    async with AsyncWebCrawler(config=browser_cfg) as crawler:
        result = await crawler.arun(url=url, config=run_cfg)

    if not result.success or not result.markdown:
        print(f"[crawler] Failed to crawl: {url} — {result.error_message}")
        return None

    return CrawledPage(
        url=url,
        title=result.metadata.get("title", url),
        content=result.markdown.fit_markdown,    # cleaned version
        metadata={
            "source": url,
            "title": result.metadata.get("title", ""),
            "description": result.metadata.get("description", ""),
        }
    )


async def crawl_urls(urls: List[str]) -> List[CrawledPage]:
    """
    Crawl multiple URLs concurrently.
    Returns only successful results.
    """
    tasks = [crawl_url(url) for url in urls]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    pages = []
    for url, result in zip(urls, results):
        if isinstance(result, Exception):
            print(f"[crawler] Exception for {url}: {result}")
        elif result is not None:
            pages.append(result)
            print(f"[crawler] ✓ Crawled: {url} ({len(result.content)} chars)")

    return pages


# ── Convenience sync wrapper for use in non-async contexts ──────────────
def crawl_urls_sync(urls: List[str]) -> List[CrawledPage]:
    return asyncio.run(crawl_urls(urls))
