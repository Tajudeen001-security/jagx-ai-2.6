# JagX Intelligence — Engineering Roadmap

**Strategy:** hybrid models, small-model-first, low-cost infrastructure, all divisions delivered in stages.

## Phase 0 — Repository stabilization

- Preserve the current nano model, tokenizer, training loop, evaluation harness, API and tests.
- Re-run CI and record the current baseline.
- Verify dependency installation on supported Python versions.
- Document known gaps and establish release/version conventions.
- Add provider and policy interfaces only with tests.

**Exit criteria:** clean baseline test run, reproducible smoke training, documented repository state.

## Phase 1 — Core platform

- Add a model-provider contract and a model gateway.
- Keep the local JagX checkpoint as one provider.
- Add one optional OpenAI-compatible provider configured only through server-side environment variables.
- Add request IDs, timeouts, input/output limits and provider health reporting.
- Add bounded task routing; no unrestricted autonomous loops.
- Add explicit capability scopes and approval gates for tool execution.

**Exit criteria:** same API can use the local model or an approved external provider; provider failure is handled safely; no credentials are exposed to clients.

## Phase 2 — Knowledge and memory

- Add curated document ingestion with provenance and licence metadata.
- Add retrieval evaluation before selecting a vector store.
- Separate task context, user memory and shared public knowledge.
- Implement access boundaries, retention, export and deletion.
- Do not use private user content for training unless there is explicit, informed opt-in.

**Exit criteria:** retrieval answers cite source records and respect access controls.

## Phase 3 — Multimodal adapters

- Image understanding and OCR/document extraction.
- Speech-to-text and text-to-speech.
- Video understanding as a later extension.
- Image generation through separately licensed providers/models.
- Add modality-specific evaluation and abuse testing.

**Exit criteria:** each modality has its own model card, evaluation set, cost/latency profile and safety tests.

## Phase 4 — Model factory and African data programme

- Establish dataset intake, licence review, provenance and quality checks.
- Add deduplication, PII detection/redaction, toxicity review and contamination checks.
- Build language evaluation sets with native-speaker review.
- Run a small supervised fine-tuning experiment on an approved dataset.
- Compare against unchanged baselines and retain failed experiments.

**Exit criteria:** reproducible training run, dataset/model cards and a measurable improvement on held-out tests.

## Phase 5 — Specialist agents

Prioritize coding, research and education agents. Add science and defensive cybersecurity assistants after evaluation and safeguards are established.

Agents must use a registered tool allowlist, scoped credentials, execution budgets and approval for external writes.

**Exit criteria:** task success measured on held-out tasks; audit trail and safe failure behavior demonstrated.

## Phase 6 — Physical and industrial research

- Begin with offline engineering analysis and simulation.
- Use ROS 2 and simulation environments for robotics research.
- Test navigation and control only in simulation or isolated test rigs.
- Add independent emergency stops, geofencing, operator supervision and safety reviews before any physical deployment.
- Keep high-impact security and military-related work defensive, protective and human-supervised.

**Exit criteria:** independent safety review and controlled test evidence before any real-world actuation.

## First 30-day priorities

1. Run and record the current test suite and CI.
2. Inspect the current inference API and model adapter code.
3. Define provider interfaces and configuration.
4. Add policy checks and request limits before tools.
5. Add tests for local-provider and remote-provider failure paths.
6. Publish an updated README and initial architecture docs.

Dates are planning windows, not performance guarantees. GPU availability, licensing, data quality and test results determine the actual schedule.
