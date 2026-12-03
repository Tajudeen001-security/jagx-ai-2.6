"""Single-provider orchestrator. No tools or external actions are executed here."""

from __future__ import annotations

from dataclasses import dataclass

from jagx.providers import ChatMessage, ModelResponse, ProviderRegistry

from .planner import TaskPlan
from .router import classify_task


@dataclass(frozen=True)
class OrchestrationResult:
    plan: TaskPlan
    response: ModelResponse


class JagXOrchestrator:
    def __init__(
        self,
        registry: ProviderRegistry,
        *,
        default_provider: str,
        default_model: str,
        max_prompt_chars: int = 20_000,
        max_tokens: int = 1024,
    ) -> None:
        if not default_provider.strip() or not default_model.strip():
            raise ValueError("default provider and model must be non-empty")
        if not 1 <= max_prompt_chars <= 100_000:
            raise ValueError("max_prompt_chars must be between 1 and 100000")
        if not 1 <= max_tokens <= 4096:
            raise ValueError("max_tokens must be between 1 and 4096")
        self.registry = registry
        self.default_provider = default_provider
        self.default_model = default_model
        self.max_prompt_chars = max_prompt_chars
        self.max_tokens = max_tokens

    def run(
        self,
        prompt: str,
        *,
        provider_id: str | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float = 0.2,
    ) -> OrchestrationResult:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if len(prompt) > self.max_prompt_chars:
            raise ValueError("prompt exceeds configured character limit")
        selected_provider = provider_id or self.default_provider
        selected_model = model or self.default_model
        selected_tokens = self.max_tokens if max_tokens is None else max_tokens
        if not 1 <= selected_tokens <= min(self.max_tokens, 4096):
            raise ValueError("max_tokens exceeds the orchestrator's configured limit")
        if not 0 <= temperature <= 2:
            raise ValueError("temperature must be between 0 and 2")

        plan = TaskPlan.create(
            intent=classify_task(prompt),
            provider_id=selected_provider,
            model=selected_model,
            max_tokens=selected_tokens,
        )
        provider = self.registry.get(selected_provider)
        response = provider.chat(
            [ChatMessage(role="user", content=prompt)],
            model=selected_model,
            max_tokens=selected_tokens,
            temperature=temperature,
        )
        return OrchestrationResult(plan=plan, response=response)
