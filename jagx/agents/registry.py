"""Explicit specialist allowlist; unknown agent IDs fail closed."""
from __future__ import annotations

from .base import AgentRequest, AgentResult, SpecialistAgent


class AgentRegistry:
    def __init__(self) -> None:
        self._agents: dict[str, SpecialistAgent] = {}

    def register(self, agent: SpecialistAgent) -> None:
        agent_id = getattr(agent, "agent_id", None)
        if not isinstance(agent_id, str) or not agent_id.strip() or agent_id == "base":
            raise ValueError("agent must define a valid specialist agent_id")
        if agent_id in self._agents:
            raise ValueError(f"agent already registered: {agent_id}")
        self._agents[agent_id] = agent

    def get(self, agent_id: str) -> SpecialistAgent:
        try:
            return self._agents[agent_id]
        except KeyError as exc:
            raise LookupError(f"unknown specialist agent: {agent_id}") from exc

    def run(self, agent_id: str, request: AgentRequest) -> AgentResult:
        return self.get(agent_id).run(request)

    def list_ids(self) -> list[str]:
        return sorted(self._agents)
