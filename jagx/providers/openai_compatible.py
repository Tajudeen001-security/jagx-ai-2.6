"""OpenAI-compatible text and image adapter using configured endpoints only."""

from __future__ import annotations

import base64
import binascii
from typing import Sequence
from urllib.parse import urlparse

import httpx

from .base import ChatMessage, ModelResponse, ProviderError


class OpenAICompatibleProvider:
    """Adapter for an administrator-configured OpenAI-compatible endpoint.

    The endpoint and credential must come from server-side configuration.
    This class deliberately does not discover or accept arbitrary user URLs.
    """

    provider_id = "openai-compatible"

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        timeout_seconds: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        parsed = urlparse(base_url)
        local_http = parsed.scheme == "http" and parsed.hostname in {
            "localhost", "127.0.0.1", "::1"
        }
        if parsed.scheme != "https" and not local_http:
            raise ValueError("provider base_url must use HTTPS (HTTP is allowed only for localhost)")
        if not parsed.netloc:
            raise ValueError("provider base_url must be an absolute URL")
        if not api_key or not api_key.strip():
            raise ValueError("provider API key is required")
        if not 1 <= timeout_seconds <= 120:
            raise ValueError("timeout_seconds must be between 1 and 120")

        self._url = base_url.rstrip("/") + "/chat/completions"
        self._api_key = api_key
        self._timeout = timeout_seconds
        self._client = client

    def _post_chat(self, payload: dict) -> dict:
        headers = {"Authorization": f"Bearer {self._api_key}"}
        try:
            if self._client is not None:
                response = self._client.post(
                    self._url, json=payload, headers=headers, timeout=self._timeout
                )
            else:
                with httpx.Client(timeout=self._timeout) as client:
                    response = client.post(self._url, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()
            if not isinstance(data, dict):
                raise ValueError("provider returned an invalid response")
            return data
        except (httpx.HTTPError, TypeError, ValueError) as exc:
            raise ProviderError(f"model provider request failed: {type(exc).__name__}") from exc

    @staticmethod
    def _response_text(data: dict) -> tuple[str, dict, dict]:
        try:
            choice = data["choices"][0]
            text = choice["message"]["content"]
            if not isinstance(text, str):
                raise ValueError("provider returned non-text message content")
            return text, choice, data.get("usage") or {}
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError("model provider returned an invalid response") from exc

    def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: str,
        max_tokens: int = 512,
        temperature: float = 0.2,
    ) -> ModelResponse:
        if not messages:
            raise ValueError("at least one message is required")
        if not model or not model.strip():
            raise ValueError("model is required")
        if not 1 <= max_tokens <= 4096:
            raise ValueError("max_tokens must be between 1 and 4096")
        if not 0 <= temperature <= 2:
            raise ValueError("temperature must be between 0 and 2")

        payload = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        data = self._post_chat(payload)
        text, choice, usage = self._response_text(data)
        return ModelResponse(
            provider=self.provider_id,
            model=str(data.get("model") or model),
            text=text,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            finish_reason=choice.get("finish_reason"),
        )

    def analyze_image(
        self,
        data_url: str,
        *,
        prompt: str,
        model: str,
        max_tokens: int = 512,
        temperature: float = 0.2,
    ) -> str:
        """Submit a validated image data URL to a configured vision-capable model."""
        if not isinstance(data_url, str) or len(data_url) > (5 * 1024 * 1024 * 4 // 3 + 256):
            raise ValueError("image data URL is invalid or too large")
        header, separator, encoded = data_url.partition(",")
        if not separator or header not in {
            "data:image/jpeg;base64", "data:image/png;base64", "data:image/webp;base64"
        }:
            raise ValueError("image must be a supported base64 data URL")
        try:
            image_bytes = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("image data URL contains invalid base64") from exc
        if not image_bytes or len(image_bytes) > 5 * 1024 * 1024:
            raise ValueError("image must contain 1 byte to 5 MiB of data")
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 4000:
            raise ValueError("prompt must contain 1 to 4000 characters")
        if not model or not model.strip():
            raise ValueError("model is required")
        if not 1 <= max_tokens <= 2048:
            raise ValueError("max_tokens must be between 1 and 2048")
        if not 0 <= temperature <= 2:
            raise ValueError("temperature must be between 0 and 2")

        payload = {
            "model": model,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        data = self._post_chat(payload)
        text, _, _ = self._response_text(data)
        return text
