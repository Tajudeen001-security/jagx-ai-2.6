# JagX specialist agents (v1)

JagX currently provides three prompt-specialized, single-provider-call agents: Research, Coding, and Education. They share the existing provider gateway and must be registered explicitly in an `AgentRegistry` before use.

## Example

```python
from jagx.agents import AgentRegistry, AgentRequest, ResearchAgent
from jagx.providers import ProviderRegistry

providers = ProviderRegistry()
# Register a configured provider before constructing agents.
agents = AgentRegistry()
agents.register(ResearchAgent(providers, provider_id="your-provider", model="your-model"))
result = agents.run("research", AgentRequest("Compare the supplied approaches"))
print(result.response.text)
```

## Boundaries

- One provider call per agent request; no autonomous planning loop.
- No web browsing, shell, file access, repository writes, commits, deployments, or external actions.
- Unknown agent IDs fail closed; no automatic fallback to another agent.
- Request size, output-token budget, and temperature are validated.
- Research prompts require source honesty; the agent cannot fetch live sources in this version.
- Coding prompts request proposed patches only; they do not execute or apply code.
- Provider credentials remain in the provider adapter, not in agent prompts.

These are prompt-specialized model calls, not independently trained specialist models. Future tool integrations must pass through the policy/authority engine, with explicit user approval for consequential actions.
