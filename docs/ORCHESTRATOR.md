# JagX Intelligence Orchestrator

The first orchestration release is deliberately conservative and inspectable.

## Request flow

1. Validate the incoming prompt and enforce a configured character limit.
2. Classify the request with transparent keyword signals into general, research, coding, education, vision, audio, or robotics.
3. Build an immutable task plan with a unique task ID and one declared step.
4. Resolve exactly the selected provider from the explicit provider registry.
5. Make one bounded model call and return both the plan and provider response.

## Current boundaries

- Classification is heuristic routing, not an advanced reasoning model.
- The router does not silently select or fall back to a provider.
- The first release performs one model call only; it does not run tools, chains, agents, or autonomous loops.
- Token and prompt limits are enforced before the provider call.
- There are no external writes, purchases, messages, deployments, or physical-device operations.
- A future policy/authority layer must be implemented before tool execution is introduced.

## Example

```python
from jagx.orchestration import JagXOrchestrator
from jagx.providers import ProviderRegistry

registry = ProviderRegistry()
registry.register(my_provider)

orchestrator = JagXOrchestrator(
    registry,
    default_provider="openai-compatible",
    default_model="your-model-id",
    max_tokens=512,
)

result = orchestrator.run("Explain how solar panels work")
print(result.plan.intent)
print(result.response.text)
```
