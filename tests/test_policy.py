import pytest

from jagx.policy import ActionRequest, ActionRisk, AuthorityEngine, DecisionStatus


def engine(**kwargs):
    defaults = {
        "allowed_tools": {"docs.read", "workspace.write", "mail.send", "robot.sim"},
        "allowed_scopes": {"documents:read", "workspace:write", "mail:send", "robot:simulate"},
        "max_budget_units": 5,
        "allow_local_writes": True,
    }
    defaults.update(kwargs)
    return AuthorityEngine(**defaults)


def request(tool="docs.read", risk=ActionRisk.READ, scopes=frozenset({"documents:read"}), budget=1, simulation=False):
    return ActionRequest(tool, "test action", risk, scopes, budget, simulation)


def test_allowlisted_read_within_scope_and_budget_is_allowed():
    decision = engine().evaluate(request())
    assert decision.status is DecisionStatus.ALLOW
    assert decision.allowed


def test_unknown_tool_is_denied_by_default():
    decision = engine().evaluate(request(tool="unknown.tool"))
    assert decision.status is DecisionStatus.DENY
    assert "allowlisted" in decision.reason


def test_unapproved_scope_and_budget_are_denied():
    assert engine().evaluate(request(scopes=frozenset({"admin:all"}))).status is DecisionStatus.DENY
    assert engine().evaluate(request(budget=6)).status is DecisionStatus.DENY


@pytest.mark.parametrize("risk", [ActionRisk.EXTERNAL_WRITE, ActionRisk.FINANCIAL])
def test_external_and_financial_actions_require_approval(risk):
    decision = engine().evaluate(request(risk=risk))
    assert decision.status is DecisionStatus.REQUIRE_APPROVAL
    assert not decision.allowed


def test_local_write_requires_policy_opt_in():
    req = request(tool="workspace.write", risk=ActionRisk.LOCAL_WRITE, scopes=frozenset({"workspace:write"}))
    assert engine(allow_local_writes=False).evaluate(req).status is DecisionStatus.DENY
    assert engine(allow_local_writes=True).evaluate(req).status is DecisionStatus.ALLOW


def test_physical_action_is_denied_unless_simulation_and_then_requires_approval():
    req = request(tool="robot.sim", risk=ActionRisk.PHYSICAL, scopes=frozenset({"robot:simulate"}))
    assert engine().evaluate(req).status is DecisionStatus.DENY
    simulated = ActionRequest(req.tool_name, req.action, req.risk, req.scopes, req.budget_units, True)
    assert engine().evaluate(simulated).status is DecisionStatus.REQUIRE_APPROVAL


def test_invalid_request_is_rejected():
    with pytest.raises(ValueError):
        ActionRequest("", "do thing", ActionRisk.READ)
    with pytest.raises(ValueError):
        ActionRequest("tool", "do thing", ActionRisk.READ, budget_units=-1)
