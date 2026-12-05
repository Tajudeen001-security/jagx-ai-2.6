"""Contracts and execution boundary for single-call specialist agents."""
from __future__ import annotations
from dataclasses import dataclass
from jagx.providers import ChatMessage, ModelResponse, ProviderRegistry


@dataclass(frozen=True)
class AgentRequest:
    prompt: str
    max_tokens: int = 768
    temperature: float = 0.2

    def __post_init__(self) -> None:
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if len(self.prompt) > 20_000:
            raise ValueError("prompt exceeds 20000 characters")
        if not 1 <= self.max_tokens <= 2048:
            raise ValueError("max_tokens must be between 1 and 2048")
        if not 0 <= self.temperature <= 2:
            raise ValueError("temperature must be between 0 and 2")


@dataclass(frozen=True)
class AgentResult:
    agent_id: str
    response: ModelResponse
    sources: tuple[object, ...] = ()


class SpecialistAgent:
    agent_id = "base"
    instruction = ""

    def __init__(self, providers: ProviderRegistry, *, provider_id: str, model: str) -> None:
        if not provider_id.strip() or not model.strip():
            raise ValueError("provider_id and model must be non-empty")
        self.providers, self.provider_id, self.model = providers, provider_id, model

    def run(self, request: AgentRequest) -> AgentResult:
        if not isinstance(request, AgentRequest):
            raise TypeError("request must be an AgentRequest")
        provider = self.providers.get(self.provider_id)
        response = provider.chat(
            [ChatMessage(role="system", content=self.instruction),
             ChatMessage(role="user", content=request.prompt)],
            model=self.model, max_tokens=request.max_tokens, temperature=request.temperature,
        )
        return AgentResult(agent_id=self.agent_id, response=response)
