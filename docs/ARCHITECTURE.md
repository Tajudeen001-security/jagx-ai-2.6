# JagX Intelligence — System Architecture

**Status:** Initial architecture baseline  
**Repository:** `Tajudeen001-security/jagx-ai-2.6`  
**Default integration target:** `main` (changes are prepared on `jagx-intelligence-foundation` first)

## 1. Mission

Evolve the existing JagX AI 2.6 training, evaluation and inference stack into a modular, multimodal African AI research platform. Build capability incrementally, measure it honestly, and retain the ability to replace individual models and services without rewriting the platform.

The project is a research and engineering programme. It must not claim frontier-level performance until independent, reproducible evaluations support that claim.

## 2. Architectural principles

1. **Model independence:** local JagX checkpoints, licensed open-weight models and approved hosted model APIs are accessed through replaceable adapters.
2. **Small, testable services:** keep orchestration, model adapters, memory, tools, evaluation and user interfaces separately testable.
3. **Human authority:** agents receive least-privilege capabilities. They cannot grant themselves permissions or silently escalate access.
4. **Data provenance:** record dataset source, licence, transformations, consent basis where applicable, and evaluation split.
5. **Privacy by design:** minimize personal data, redact sensitive data before training, enforce retention/deletion rules, and never train on private user data by default.
6. **Evidence before claims:** every model release includes a model card, data card, evaluation report and known-limitations list.
7. **Safe physical integration:** robotics, vehicles and aerospace work begins in simulation and offline analysis. Real-world actuation requires independent safety controls and accountable human authorization.
8. **Low-cost first:** use CPU services for orchestration and metadata; run GPU training/inference as scheduled jobs when resources are available.

## 3. Logical architecture

```text
Clients (web / mobile / desktop / API)
                |
        API + Authentication
                |
      Policy / Authority Engine
                |
      Central Orchestrator
       /       |        \
  Task plan  Memory   Evaluation
       |
     Model Gateway
       |
  +----+---------+------------------+
  |              |                  |
JagX local    Open-weight       Hosted compatible
models        model runtime     provider adapters
  |              |                  |
  +--------------+------------------+
                 |
          Specialist agents
     research / coding / vision /
     speech / education / science
                 |
       Approved tools and data
                 |
       Audit log + observability
```

The diagram describes target boundaries, not all currently implemented components.

## 4. Existing foundation to preserve

The current repository already provides:
- A small decoder-only transformer and tokenizer.
- Synthetic data preparation and token-shard pipeline.
- Training and checkpointing.
- Evaluation adapters and benchmark CLI.
- LoRA fine-tuning path for an open-weight base (not yet verified end-to-end).
- FastAPI inference server and demo UI.
- Unit tests and a CI workflow definition.

The current `jagx-nano-2.6m` checkpoint is a 3.15M-parameter smoke-test baseline trained on synthetic data. It is not a general-purpose assistant or frontier model.

## 5. Target service boundaries

### Core inference
Owns local checkpoint loading, tokenization, generation and health reporting. Keep the existing `jagx.model`, `jagx.train` and `jagx.tokenizer` responsibilities focused.

### Model gateway
Provides one internal interface for multiple model backends. Each adapter declares capabilities, limits, provenance and whether requests leave JagX-controlled infrastructure. Provider credentials are server-side environment secrets only.

### Orchestrator
Classifies a request, creates a bounded plan, selects an approved capability, invokes tools through policy checks, and verifies the result. It must enforce time, token, tool-call and recursion budgets.

### Memory and retrieval
Separate short-lived task state from durable user memory and curated knowledge. Retrieval must enforce tenant/user access boundaries. Support export, correction and deletion. No implicit use of private conversations as training data.

### Tool registry
Tools are registered with schemas, scopes, timeouts and risk levels. Read-only tools are preferred. External writes, purchases, deployments, messages and physical actions require explicit approval.

### Evaluation
Version evaluation sets and record model hash, adapter, prompt template, decoding settings, hardware, date, dataset version and raw results. Never compare scores from incompatible test conditions.

## 6. Suggested implementation layout

The current `jagx/` package remains the core training/inference implementation. Add modules incrementally:

```text
jagx/
  providers/       # model adapter contracts and implementations
  orchestration/   # bounded task planning and routing
  policy/          # permissions, approvals and audit events
  memory/          # retrieval interfaces and storage adapters
  tools/            # allowlisted tool registry
  evaluation/       # broader, versioned evaluation suites
  multimodal/       # vision, audio and document adapters
  robotics/         # simulation interfaces; no direct hardware control initially
```

Do not create empty placeholder packages until a tested use case needs them.

## 7. Deployment topology

- **API/control plane:** lightweight Python service.
- **Inference workers:** separately deployable CPU or GPU processes.
- **Training jobs:** reproducible, scheduled GPU workloads; not part of the always-on API.
- **Metadata store:** PostgreSQL when durable shared state is required.
- **Vector retrieval:** pgvector only after a measured retrieval use case exists.
- **Object storage:** datasets and model artifacts with access controls, checksums and lifecycle policies.
- **Observability:** structured logs, request IDs, metrics and error traces with secrets and personal data redacted.

Avoid introducing multiple databases, queues or cloud vendors before there is a concrete need.

## 8. Release gates

A feature is not production-ready until:
- Tests cover normal, invalid and adversarial inputs.
- Authorization is checked server-side.
- Secrets and personal data are not logged.
- Failure and timeout behavior is defined.
- Documentation and operational limits are updated.
- A human reviewer approves high-impact capability changes.
