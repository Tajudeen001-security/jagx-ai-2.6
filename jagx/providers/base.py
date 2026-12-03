"""Provider-neutral contracts used by JagX Intelligence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence, runtime_checkable


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str

    def __post_init__(self) -> None:
        if self.role not in {"system", "user", "assistant"}:
            raise ValueError("role must be system, user, or assistant")
        if not isinstance(self.content, str) or not self.content.strip():
            raise ValueError("message content must be a non-empty string")


@dataclass(frozen=True)
class ModelResponse:
    provider: str
    model: str
    text: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    finish_reason: str | None = None


class ProviderError(RuntimeError):
    """Safe, provider-neutral error; never include credentials in its message."""


@runtime_checkable
class ModelProvider(Protocol):
    provider_id: str

    def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: str,
        max_tokens: int = 512,
        temperature: float = 0.2,
    ) -> ModelResponse:
        """Run one bounded chat completion."""
        ...
