"""Bounded orchestrator with optional specialist-agent routing.

No tools or external actions are executed by this module.
"""
from __future__ import annotations

from dataclasses import dataclass

from jagx.agents import AgentRegistry, AgentRequest
from jagx.providers import ChatMessage, ModelResponse, ProviderRegistry

from .planner import TaskPlan
from .router import TaskIntent, classify_task


@dataclass(frozen=True)
class OrchestrationResult:
    plan: TaskPlan
    response: ModelResponse
    agent_id: str | None = None


_SPECIALIST_BY_INTENT = {
    TaskIntent.RESEARCH: "research",
    TaskIntent.CODING: "coding",
    TaskIntent.EDUCATION: "education",
}


class JagXOrchestrator:
    def __init__(
        self,
        registry: ProviderRegistry,
        *,
        default_provider: str,
        default_model: str,
        agent_registry: AgentRegistry | None = None,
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
        self.agent_registry = agent_registry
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

        intent = classify_task(prompt)
        agent_id = _SPECIALIST_BY_INTENT.get(intent)
        use_specialist = (
            self.agent_registry is not None
            and agent_id is not None
            and provider_id is None
            and model is None
        )

        if use_specialist:
            agent = self.agent_registry.get(agent_id)
            agent_tokens = min(selected_tokens, 2048)
            plan = TaskPlan.create(
                intent=intent,
                provider_id=agent.provider_id,
                model=agent.model,
                max_tokens=agent_tokens,
            )
            result = agent.run(
                AgentRequest(prompt=prompt, max_tokens=agent_tokens, temperature=temperature)
            )
            return OrchestrationResult(plan=plan, response=result.response, agent_id=result.agent_id)

        plan = TaskPlan.create(
            intent=intent,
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
