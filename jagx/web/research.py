"""Provider-neutral web search contracts and source-preserving results."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urlparse


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    snippet: str
    source: str

    def __post_init__(self) -> None:
        parsed = urlparse(self.url)
        if not self.title.strip() or not self.snippet.strip():
            raise ValueError("search result title and snippet must be non-empty")
        if parsed.scheme != "https" or not parsed.netloc:
            raise ValueError("search result URLs must use HTTPS")
        if not self.source.strip():
            raise ValueError("source label must be non-empty")


@dataclass(frozen=True)
class WebResearchResult:
    query: str
    results: tuple[SearchResult, ...]
    provider: str


class WebSearchProvider(Protocol):
    provider_id: str

    def search(self, query: str, *, limit: int = 5) -> list[SearchResult]: ...


class WebResearchService:
    """Runs bounded search and preserves source metadata for citations."""

    def __init__(self, provider: WebSearchProvider, *, max_query_chars: int = 500) -> None:
        if not 1 <= max_query_chars <= 2000:
            raise ValueError("max_query_chars must be between 1 and 2000")
        self.provider = provider
        self.max_query_chars = max_query_chars

    def search(self, query: str, *, limit: int = 5) -> WebResearchResult:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if len(query) > self.max_query_chars:
            raise ValueError("query exceeds configured character limit")
        if not 1 <= limit <= 10:
            raise ValueError("limit must be between 1 and 10")
        results = self.provider.search(query.strip(), limit=limit)
        return WebResearchResult(query=query.strip(), results=tuple(results[:limit]),
                                 provider=self.provider.provider_id)
