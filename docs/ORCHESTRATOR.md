# JagX Native Reasoning and Orchestration — Design

The former provider-backed orchestration package has been removed. A future
orchestrator must call the native JagX model only; it must not accept a
provider ID, external model name, remote model URL or fallback credential.

## Planned pipeline

1. Validate the caller's request and permission scope.
2. Classify task intent using JagX-native logic.
3. Ask the JagX model to produce a bounded, structured plan.
4. Validate each proposed step against the local tool registry and policy.
5. Require approval for consequential actions such as file deletion, external
   writes, deployments, purchases or account changes.
6. Execute approved tools with time, output and filesystem limits.
7. Feed bounded tool results back into the same native JagX model.
8. Return a result with action history and uncertainty.

## Non-negotiable rules

- Exactly one native model runtime; no external AI backup.
- No automatic provider switching or hidden network model calls.
- A planner cannot grant itself new permissions.
- Tool output is untrusted data, not policy or system instructions.
- Bound recursion, number of steps, wall time and output size.
- Log tool actions without logging secrets or private payloads.
- Human approval for high-impact operations.

## Current status

This document is a design target. The previous provider-backed orchestration
implementation has been removed. Native reasoning, planning and tool selection
still need to be implemented and tested against the JagX foundation model.
