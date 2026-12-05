"""Conservative policy evaluation; this module does not execute tools."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable

from .models import ActionRequest, ActionRisk


class DecisionStatus(str, Enum):
    ALLOW = "allow"
    REQUIRE_APPROVAL = "require_approval"
    DENY = "deny"


@dataclass(frozen=True)
class PolicyDecision:
    status: DecisionStatus
    reason: str

    @property
    def allowed(self) -> bool:
        return self.status is DecisionStatus.ALLOW


class AuthorityEngine:
    """Evaluate proposed actions against explicit tool, scope and budget limits.

    No action is run here. Callers must enforce the returned decision at the
    execution boundary and obtain approval through a separate trusted channel.
    """

    _APPROVAL_RISKS = frozenset(
        {ActionRisk.EXTERNAL_WRITE, ActionRisk.FINANCIAL, ActionRisk.PHYSICAL}
    )

    def __init__(
        self,
        *,
        allowed_tools: Iterable[str] = (),
        allowed_scopes: Iterable[str] = (),
        max_budget_units: float = 0.0,
        allow_local_writes: bool = False,
    ) -> None:
        if max_budget_units < 0:
            raise ValueError("max_budget_units cannot be negative")
        self.allowed_tools = frozenset(allowed_tools)
        self.allowed_scopes = frozenset(allowed_scopes)
        self.max_budget_units = float(max_budget_units)
        self.allow_local_writes = allow_local_writes

    def evaluate(self, request: ActionRequest) -> PolicyDecision:
        if request.tool_name not in self.allowed_tools:
            return PolicyDecision(DecisionStatus.DENY, "tool is not allowlisted")
        if not request.scopes.issubset(self.allowed_scopes):
            return PolicyDecision(DecisionStatus.DENY, "requested scope is not allowlisted")
        if request.budget_units > self.max_budget_units:
            return PolicyDecision(DecisionStatus.DENY, "action exceeds configured budget")
        if request.risk is ActionRisk.PHYSICAL:
            if not request.simulation_only:
                return PolicyDecision(DecisionStatus.DENY, "physical actions are disabled outside simulation")
            return PolicyDecision(DecisionStatus.REQUIRE_APPROVAL, "simulation action requires explicit human approval")
        if request.risk in self._APPROVAL_RISKS:
            return PolicyDecision(DecisionStatus.REQUIRE_APPROVAL, "high-impact action requires explicit human approval")
        if request.risk is ActionRisk.LOCAL_WRITE and not self.allow_local_writes:
            return PolicyDecision(DecisionStatus.DENY, "local writes are disabled by policy")
        return PolicyDecision(DecisionStatus.ALLOW, "tool, scope, risk and budget checks passed")
