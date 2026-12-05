"""Optional Serper web-search adapter; credentials stay server-side."""
from __future__ import annotations

import httpx

from .research import SearchResult


class SerperSearchProvider:
    provider_id = "serper"

    def __init__(self, api_key: str, *, timeout: float = 15.0,
                 transport: httpx.BaseTransport | None = None) -> None:
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("Serper API key is required")
        if not 1 <= timeout <= 60:
            raise ValueError("timeout must be between 1 and 60 seconds")
        self._api_key = api_key.strip()
        self._timeout = timeout
        self._transport = transport

    def search(self, query: str, *, limit: int = 5) -> list[SearchResult]:
        if not isinstance(query, str) or not query.strip() or len(query) > 500:
            raise ValueError("query must contain 1–500 characters")
        if not 1 <= limit <= 10:
            raise ValueError("limit must be between 1 and 10")
        try:
            with httpx.Client(timeout=self._timeout, transport=self._transport) as client:
                response = client.post(
                    "https://google.serper.dev/search",
                    headers={"X-API-KEY": self._api_key, "Content-Type": "application/json"},
                    json={"q": query.strip(), "num": limit},
                )
                response.raise_for_status()
                payload = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise RuntimeError("web search provider request failed") from exc

        organic = payload.get("organic", [])
        if not isinstance(organic, list):
            raise RuntimeError("web search provider returned an invalid response")
        results: list[SearchResult] = []
        for item in organic[:limit]:
            if not isinstance(item, dict):
                continue
            try:
                results.append(SearchResult(
                    title=str(item["title"]).strip(),
                    url=str(item["link"]).strip(),
                    snippet=str(item.get("snippet") or "No snippet supplied.").strip(),
                    source="Serper web search",
                ))
            except (KeyError, TypeError, ValueError):
                continue
        return results
