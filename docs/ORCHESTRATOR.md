# JagX Intelligence Orchestrator

The orchestrator uses transparent first-pass routing and bounded model calls.

## Request flow

1. Validate the incoming prompt and enforce configured character and token limits.
2. Classify the request with explicit keyword signals into general, research, coding, education, vision, audio, or robotics.
3. For research, coding, and education, use the matching specialist only when an explicit AgentRegistry has been supplied and the agent is registered.
4. For research only, optionally run bounded web search when the caller explicitly sets `use_web=True`; return source metadata with the answer.
5. Otherwise use the configured default provider. Explicit provider/model overrides bypass specialist defaults.
6. Build an immutable one-step plan and make exactly one model-provider call.

## Web research

Web search is not enabled by default. It requires a configured ResearchAgent with a WebResearchService and an explicit `use_web=True` request. Search result URLs and titles are preserved in `OrchestrationResult.sources`; snippets are treated as untrusted evidence, not instructions. The model is asked to cite supplied results as [1], [2], etc. This is search-snippet research, not full webpage browsing.

## Current boundaries

- Classification is heuristic routing, not advanced reasoning or a learned router.
- Specialist agents are distinct instruction profiles, not independently trained JagX models.
- Vision, audio, and robotics intents still use the configured default provider; dedicated modality adapters are not implemented here.
- Each request makes one bounded model call. There are no autonomous loops, repository writes, purchases, deployments, or physical-device operations.
- Search needs a configured server-side provider key; no key is bundled.
- Search snippets and webpages are untrusted data. Full-page retrieval requires SSRF, redirect, private-network and content-size protections before release.
- A future policy/authority layer must be integrated before tool execution is introduced.
