"""Small, inspectable plans with a hard one-step execution ceiling."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import uuid4

from .router import TaskIntent


@dataclass(frozen=True)
class TaskStep:
    name: str
    description: str


@dataclass(frozen=True)
class TaskPlan:
    task_id: str
    intent: TaskIntent
    provider_id: str
    model: str
    steps: tuple[TaskStep, ...]
    max_tokens: int

    @classmethod
    def create(
        cls,
        *,
        intent: TaskIntent,
        provider_id: str,
        model: str,
        max_tokens: int,
    ) -> "TaskPlan":
        if not provider_id.strip() or not model.strip():
            raise ValueError("provider_id and model must be non-empty")
        if not 1 <= max_tokens <= 4096:
            raise ValueError("max_tokens must be between 1 and 4096")
        return cls(
            task_id=str(uuid4()),
            intent=intent,
            provider_id=provider_id,
            model=model,
            steps=(TaskStep("generate_response", "Send the user request to one explicitly selected model provider."),),
            max_tokens=max_tokens,
        )
