"""Bounded web-search interfaces for JagX Intelligence."""
from .research import SearchResult, WebResearchResult, WebResearchService
from .serper import SerperSearchProvider

__all__ = ["SearchResult", "WebResearchResult", "WebResearchService", "SerperSearchProvider"]
