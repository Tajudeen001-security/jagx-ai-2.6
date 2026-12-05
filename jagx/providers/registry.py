"""Explicit provider registry. No silent provider fallback is performed."""

from __future__ import annotations

from .base import ModelProvider, ProviderError


class ProviderRegistry:
    def __init__(self) -> None:
        self._providers: dict[str, ModelProvider] = {}

    def register(self, provider: ModelProvider) -> None:
        provider_id = getattr(provider, "provider_id", None)
        if not isinstance(provider_id, str) or not provider_id.strip():
            raise ValueError("provider must define a non-empty provider_id")
        if provider_id in self._providers:
            raise ValueError(f"provider already registered: {provider_id}")
        self._providers[provider_id] = provider

    def get(self, provider_id: str) -> ModelProvider:
        try:
            return self._providers[provider_id]
        except KeyError as exc:
            raise ProviderError(f"unknown model provider: {provider_id}") from exc

    def list_ids(self) -> list[str]:
        return sorted(self._providers)
