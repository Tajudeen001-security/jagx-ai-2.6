# JagX Intelligence — Model Provider Gateway

## What this milestone adds

The `jagx.providers` package defines a provider-neutral chat contract, a strict explicit registry and an OpenAI-compatible HTTP adapter. It allows JagX to integrate compatible local or hosted inference services without coupling orchestration to one vendor API.

## Current scope

- Typed message and response objects.
- Provider protocol.
- Explicit provider registration and lookup.
- HTTPS-only remote endpoints (HTTP permitted only for localhost).
- Server-side bearer credentials.
- Bounded output tokens and request timeout.
- Safe error messages that do not expose credentials or response bodies.
- Mocked unit tests; tests do not require a live provider or network.

## Example

```python
from jagx.providers import ChatMessage, ProviderRegistry
from jagx.providers.openai_compatible import OpenAICompatibleProvider

provider = OpenAICompatibleProvider(
    base_url="https://your-approved-endpoint.example/v1",
    api_key="read-from-server-environment",
)
registry = ProviderRegistry()
registry.register(provider)

result = registry.get("openai-compatible").chat(
    [ChatMessage("user", "Explain photosynthesis simply.")],
    model="your-configured-model",
    max_tokens=256,
)
print(result.text)
```

Do not put API keys in frontend code, source control, logs or user-visible errors. Configure provider URLs and credentials only through trusted server-side settings.

## Deliberate limitations

This is an adapter layer, not yet a public API route or autonomous agent. It does not automatically send user data to external providers. A later gateway endpoint must add authentication, per-user authorization, rate limits, data-disclosure controls, audit events and provider allowlisting before it is exposed.

The local JagX nano inference path remains unchanged and is not silently replaced by a hosted model. No provider is selected automatically and no silent fallback occurs.
