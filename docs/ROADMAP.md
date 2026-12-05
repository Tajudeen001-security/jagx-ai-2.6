# JagX Intelligence — Engineering Roadmap

**Strategy:** hybrid models, small-model-first, low-cost infrastructure, all divisions delivered in stages.

## Phase 0 — Repository stabilization
- Preserve the current nano model, tokenizer, training loop, evaluation harness, API and tests.
- Re-run CI and record the current baseline.
- Verify dependency installation on supported Python versions.
- Document known gaps and establish release/version conventions.
- Add provider and policy interfaces only with tests.

**Exit criteria:** clean baseline test run, reproducible smoke training, documented repository state.

## Phase 1 — Core platform\n- Add a local laptop runner, hardware check and cross-platform setup guide; keep the local inference server bound to loopback by default.
- Add a model-provider contract and a model gateway.
- Keep the local JagX checkpoint as one provider.
- Add optional compatible providers configured only through server-side environment variables.
- Add request IDs, timeouts, input/output limits and provider health reporting.
- Add bounded task routing; no unrestricted autonomous loops.
- Add explicit capability scopes and approval gates for tool execution.

**Exit criteria:** same API can use the local model or an approved external provider; provider failure is handled safely; no credentials are exposed to clients. Local laptop setup is documented for Windows, macOS and Linux.

## Phase 2 — Knowledge and memory
- Add curated document ingestion with provenance and licence metadata.
- Add retrieval evaluation before selecting a vector store.
- Separate task context, user memory and shared public knowledge.
- Implement access boundaries, retention, export and deletion.
- Do not use private user content for training unless there is explicit, informed opt-in.

**Exit criteria:** retrieval answers cite source records and respect access controls.

## Phase 3 — Multimodal adapters
- Image understanding, camera-frame contracts and OCR/document extraction (image, PDF, DOCX and XLSX).
- Upload-based speech-to-text, user-triggered text-to-speech, and browser push-to-talk voice conversations are implemented through configured providers. The browser voice flow records up to 60 seconds per turn after explicit microphone permission, then transcribes, generates a conversational reply, and speaks it. Continuous streaming/full-duplex voice remains pending.
- Live video understanding after bounded client capture and privacy controls.
- Image generation through separately licensed providers/models.
- Add modality-specific evaluation and abuse testing.

**Exit criteria:** each modality has its own model card, evaluation set, cost/latency profile and safety tests.

## Phase 4 — Internet and cultural knowledge
- Add source-preserving web search, safe page retrieval and citation-aware synthesis.
- Build African and global cultural knowledge collections with licensing, provenance and community review.
- Prioritize African languages with native-speaker evaluation, including Yoruba, Hausa, Igbo and additional languages across regions.
- Measure factuality, source quality, language quality and cultural representation.

**Exit criteria:** reproducible retrieval evaluation, cited answers, documented dataset/model cards and reviewed language benchmarks.

## Phase 5 — Model factory and specialist agents
- Establish dataset intake, licence review, provenance and quality checks.
- Add deduplication, PII detection/redaction, toxicity review and contamination checks.
- Run small supervised fine-tuning experiments on approved datasets.
- Compare against unchanged baselines and retain failed experiments.

**Exit criteria:** reproducible training runs and measurable improvements on held-out tests.

## Phase 6 — Physical and industrial research
- Begin with offline engineering analysis and simulation.
- Use ROS 2 and simulation environments for robotics research.
- Test navigation and control only in simulation or isolated test rigs.
- Add independent emergency stops, geofencing, operator supervision and safety reviews before physical deployment.

**Exit criteria:** independent safety review and controlled test evidence before any real-world actuation.

Dates are planning windows, not performance guarantees. GPU availability, licensing, data quality and test results determine the actual schedule.
