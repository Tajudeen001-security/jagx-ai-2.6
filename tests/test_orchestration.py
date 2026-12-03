import pytest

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


def make_orchestrator():
    registry = ProviderRegistry()
    provider = FakeProvider()
    registry.register(provider)
    return JagXOrchestrator(
        registry,
        default_provider="fake",
        default_model="jagx-test",
        max_prompt_chars=100,
        max_tokens=128,
    ), provider


def test_router_classifies_common_specialist_tasks():
    assert classify_task("Please debug this Python function") == TaskIntent.CODING
    assert classify_task("Teach me this lesson for my exam") == TaskIntent.EDUCATION
    assert classify_task("Research this and provide sources") == TaskIntent.RESEARCH
    assert classify_task("What is the capital of Nigeria?") == TaskIntent.GENERAL


def test_orchestrator_executes_exactly_one_bounded_provider_call():
    orchestrator, provider = make_orchestrator()
    result = orchestrator.run("Explain how transformers work", max_tokens=64)
    assert result.plan.intent == TaskIntent.EDUCATION
    assert len(result.plan.steps) == 1
    assert result.plan.max_tokens == 64
    assert result.response.text == "JagX test response"
    assert len(provider.calls) == 1
    assert provider.calls[0][2] == 64


def test_orchestrator_allows_explicit_provider_and_model_override():
    orchestrator, provider = make_orchestrator()
    result = orchestrator.run("Hello", provider_id="fake", model="custom")
    assert result.plan.provider_id == "fake"
    assert result.plan.model == "custom"
    assert provider.calls[0][1] == "custom"


@pytest.mark.parametrize("prompt", ["", "  ", "x" * 101])
def test_orchestrator_rejects_empty_or_oversized_prompt(prompt):
    orchestrator, _ = make_orchestrator()
    with pytest.raises(ValueError):
        orchestrator.run(prompt)


def test_orchestrator_rejects_unbounded_generation():
    orchestrator, _ = make_orchestrator()
    with pytest.raises(ValueError):
        orchestrator.run("Hello", max_tokens=129)
    with pytest.raises(ValueError):
        orchestrator.run("Hello", temperature=2.1)
