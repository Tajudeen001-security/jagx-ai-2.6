import pytest

from jagx.agents import AgentRegistry, CodingAgent, EducationAgent, ResearchAgent
from jagx.orchestration import JagXOrchestrator, TaskIntent, classify_task
from jagx.providers import ModelResponse, ProviderRegistry


class FakeProvider:
    provider_id = "fake"

    def __init__(self):
        self.calls = []

    def chat(self, messages, *, model, max_tokens=512, temperature=0.2):
        self.calls.append((messages, model, max_tokens, temperature))
        return ModelResponse(
            provider=self.provider_id,
            model=model,
            text="JagX test response",
            finish_reason="stop",
        )


def make_orchestrator(*, with_agents=False):
    registry = ProviderRegistry()
    provider = FakeProvider()
    registry.register(provider)
    agents = None
    if with_agents:
        agents = AgentRegistry()
        agents.register(ResearchAgent(registry, provider_id="fake", model="research-model"))
        agents.register(CodingAgent(registry, provider_id="fake", model="coding-model"))
        agents.register(EducationAgent(registry, provider_id="fake", model="education-model"))
    return JagXOrchestrator(
        registry,
        default_provider="fake",
        default_model="jagx-test",
        agent_registry=agents,
        max_prompt_chars=100,
        max_tokens=128,
    ), provider, agents


def test_router_classifies_common_specialist_tasks():
    assert classify_task("Please debug this Python function") == TaskIntent.CODING
    assert classify_task("Teach me this lesson for my exam") == TaskIntent.EDUCATION
    assert classify_task("Research this and provide sources") == TaskIntent.RESEARCH
    assert classify_task("What is the capital of Nigeria?") == TaskIntent.GENERAL


def test_orchestrator_executes_exactly_one_bounded_provider_call():
    orchestrator, provider, _ = make_orchestrator()
    result = orchestrator.run("Explain how transformers work", max_tokens=64)
    assert result.plan.intent == TaskIntent.EDUCATION
    assert len(result.plan.steps) == 1
    assert result.plan.max_tokens == 64
    assert result.response.text == "JagX test response"
    assert len(provider.calls) == 1
    assert provider.calls[0][2] == 64


@pytest.mark.parametrize(
    ("prompt", "expected_agent", "expected_model"),
    [
        ("Teach me algebra for my exam", "education", "education-model"),
        ("Please debug this Python function", "coding", "coding-model"),
        ("Research this topic and cite evidence", "research", "research-model"),
    ],
)
def test_specialist_routing_uses_registered_agent_once(prompt, expected_agent, expected_model):
    orchestrator, provider, _ = make_orchestrator(with_agents=True)
    result = orchestrator.run(prompt, max_tokens=64)
    assert result.agent_id == expected_agent
    assert result.plan.model == expected_model
    assert len(result.plan.steps) == 1
    assert len(provider.calls) == 1
    assert provider.calls[0][1] == expected_model
    assert provider.calls[0][2] == 64
    assert provider.calls[0][0][0].role == "system"


def test_general_and_unimplemented_intents_use_default_provider():
    orchestrator, provider, _ = make_orchestrator(with_agents=True)
    result = orchestrator.run("What is the capital of Nigeria?")
    assert result.agent_id is None
    assert result.plan.model == "jagx-test"
    assert len(provider.calls) == 1
    assert provider.calls[0][0][0].role == "user"


def test_explicit_provider_override_bypasses_specialist_defaults():
    orchestrator, provider, _ = make_orchestrator(with_agents=True)
    result = orchestrator.run("Teach me algebra", provider_id="fake", model="custom")
    assert result.agent_id is None
    assert result.plan.model == "custom"
    assert provider.calls[0][1] == "custom"


def test_missing_specialist_is_not_silently_replaced():
    orchestrator, _, agents = make_orchestrator(with_agents=True)
    agents._agents.pop("coding")
    with pytest.raises(LookupError):
        orchestrator.run("Debug this Python bug")


@pytest.mark.parametrize("prompt", ["", "  ", "x" * 101])
def test_orchestrator_rejects_empty_or_oversized_prompt(prompt):
    orchestrator, _, _ = make_orchestrator()
    with pytest.raises(ValueError):
        orchestrator.run(prompt)


def test_orchestrator_rejects_unbounded_generation():
    orchestrator, _, _ = make_orchestrator()
    with pytest.raises(ValueError):
        orchestrator.run("Hello", max_tokens=129)
    with pytest.raises(ValueError):
        orchestrator.run("Hello", temperature=2.1)
