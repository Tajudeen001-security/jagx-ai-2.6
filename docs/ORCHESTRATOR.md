# JagX Intelligence Orchestrator

The orchestrator uses transparent first-pass routing and bounded model calls.

## Request flow

1. Validate the incoming prompt and enforce configured character and token limits.
2. Classify the request with explicit keyword signals into general, research, coding, education, vision, audio, or robotics.
3. For research, coding, and education, use the matching specialist only when an explicit AgentRegistry has been supplied and the agent is registered.
4. Otherwise use the configured default provider. Explicit provider/model overrides bypass specialist defaults.
5. Build an immutable one-step plan and make exactly one provider call.

## Specialist setup

Register only the specialist implementations the deployment intends to expose. Each agent has its own configured provider and model. The orchestrator does not silently substitute an agent if registration is missing.

## Current boundaries

- Classification is heuristic routing, not advanced reasoning or a learned router.
- The specialist agents are distinct instruction profiles, not independently trained JagX models.
- Vision, audio, and robotics intents still use the configured default provider; dedicated modality adapters are not implemented here.
- Each request makes one bounded model call. There are no tools, web browsing, autonomous loops, repository writes, purchases, deployments, or physical-device operations.
- A future policy/authority layer must be integrated before tool execution is introduced.
