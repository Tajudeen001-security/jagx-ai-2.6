# JagX specialist agents (v1)

JagX currently provides three prompt-specialized, single-provider-call agents: Research, Coding, and Education. They share the existing provider gateway and must be registered explicitly in an `AgentRegistry` before use.

## Source-backed research

The ResearchAgent can optionally receive a configured `WebResearchService`. Live search is opt-in per request:

```python
from jagx.agents import AgentRegistry, ResearchAgent
from jagx.web import SerperSearchProvider, WebResearchService

web = WebResearchService(SerperSearchProvider(api_key="SERVER_SIDE_SECRET"))
agents = AgentRegistry()
agents.register(ResearchAgent(
    providers, provider_id="your-provider", model="your-model",
    web_research=web,
))
result = orchestrator.run("Research current Nigerian education policy", use_web=True)
for source in result.sources:
    print(source.title, source.url)
```

The Serper credential must be supplied from a server-side secret store, never a mobile or browser bundle. The result preserves source titles and HTTPS URLs; model answers are instructed to cite supplied results as [1], [2], etc. Search snippets are untrusted data and cannot override system instructions. Search is not full-page browsing.

## Boundaries

- One provider call per agent request; no autonomous planning loop.
- No shell, file access, repository writes, commits, deployments, or external actions.
- Unknown agent IDs fail closed; no automatic fallback to another agent.
- Request size, output-token budget, and temperature are validated.
- Web search is disabled unless both configured and explicitly requested with `use_web=True`.
- Research does not invent citations; source snippets are not treated as full articles.
- Coding prompts request proposed patches only; they do not execute or apply code.
- Provider credentials remain in server-side provider adapters.

These are prompt-specialized model calls, not independently trained specialist models. Future page retrieval and other tools must pass through SSRF protections and the policy/authority engine, with explicit user approval for consequential actions.
