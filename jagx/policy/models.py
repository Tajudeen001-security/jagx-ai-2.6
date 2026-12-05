"""Typed requests and risk levels for proposed actions."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class ActionRisk(str, Enum):
    READ = "read"
    LOCAL_WRITE = "local_write"
    EXTERNAL_WRITE = "external_write"
    FINANCIAL = "financial"
    PHYSICAL = "physical"


@dataclass(frozen=True)
class ActionRequest:
    tool_name: str
    action: str
    risk: ActionRisk
    scopes: frozenset[str] = field(default_factory=frozenset)
    budget_units: float = 0.0
    simulation_only: bool = False

    def __post_init__(self) -> None:
        if not self.tool_name.strip() or not self.action.strip():
            raise ValueError("tool_name and action must be non-empty")
        if not isinstance(self.risk, ActionRisk):
            raise ValueError("risk must be an ActionRisk value")
        if any(not isinstance(scope, str) or not scope.strip() for scope in self.scopes):
            raise ValueError("scopes must contain non-empty strings")
        if self.budget_units < 0:
            raise ValueError("budget_units cannot be negative")
