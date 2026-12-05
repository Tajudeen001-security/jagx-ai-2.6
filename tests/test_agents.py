import pytest
from jagx.agents import AgentRegistry, AgentRequest, CodingAgent, EducationAgent, ResearchAgent
from jagx.providers import ModelResponse, ProviderRegistry

class FakeProvider:
    provider_id = "fake"
    def __init__(self): self.calls = []
    def chat(self, messages, *, model, max_tokens=512, temperature=0.2):
        self.calls.append((messages, model, max_tokens, temperature))
        return ModelResponse(provider="fake", model=model, text="ok")

def setup_registry():
    providers = ProviderRegistry(); fake = FakeProvider(); providers.register(fake)
    agents = AgentRegistry()
    for cls in (ResearchAgent, CodingAgent, EducationAgent):
        agents.register(cls(providers, provider_id="fake", model="test-model"))
    return agents, fake

def test_three_explicit_specialists_are_registered():
    agents, _ = setup_registry()
    assert agents.list_ids() == ["coding", "education", "research"]

def test_agent_makes_one_bounded_provider_call():
    agents, fake = setup_registry()
    result = agents.run("coding", AgentRequest("Review this function", max_tokens=300))
    assert result.agent_id == "coding" and result.response.text == "ok"
    assert len(fake.calls) == 1
    messages, model, tokens, _ = fake.calls[0]
    assert messages[0].role == "system" and messages[1].role == "user"
    assert model == "test-model" and tokens == 300

def test_unknown_agent_fails_closed():
    agents, _ = setup_registry()
    with pytest.raises(LookupError): agents.run("shell", AgentRequest("run command"))

def test_request_bounds():
    with pytest.raises(ValueError): AgentRequest(" ")
    with pytest.raises(ValueError): AgentRequest("x", max_tokens=2049)
    with pytest.raises(ValueError): AgentRequest("x", temperature=2.1)

def test_duplicate_agent_rejected():
    agents, _ = setup_registry()
    with pytest.raises(ValueError): agents.register(ResearchAgent(agents._agents["research"].providers, provider_id="fake", model="x"))
