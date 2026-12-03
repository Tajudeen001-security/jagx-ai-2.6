# JagX Authority and Policy Engine

The policy package evaluates proposed actions before any future tool-execution layer. It does **not** execute tools, grant permissions, or provide a complete security boundary on its own.

## Decision model

- **Allow**: the tool is explicitly allowlisted, requested scopes are within the allowlist, the budget is within the configured ceiling, and the risk class is permitted.
- **Require approval**: external writes and financial actions always require a separate human approval. Physical actions are denied outside simulation; simulation actions still require approval.
- **Deny**: unknown tools, unapproved scopes, budget overruns, and local writes when local-write permission is disabled.

## Safe integration requirements

1. Evaluate every proposed action at the execution boundary; never rely only on an upstream planner or model response.
2. Treat model-generated tool names, scopes, risk labels, and arguments as untrusted input. Resolve tool identity and risk from trusted server-side registrations.
3. Obtain approvals through a trusted user interface or authenticated control plane, bound to the exact action and arguments. An approval must not be inferred from conversation text.
4. Keep credentials out of policy requests and audit records. Record decision, actor, tool identifier, action digest, timestamp, and approval reference in a protected audit system.
5. Do not connect this v1 policy module directly to real-world actuators, payment rails, deployment systems, or outbound messaging.

The current implementation is a conservative decision primitive. It has no persistent budget accounting, approval workflow, authenticated identity, tamper-resistant audit log, or runtime enforcement integration yet. Those are required before production tool execution.
