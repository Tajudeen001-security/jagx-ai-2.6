# JagX Native Intelligence Roadmap

**Direction:** one independently trained JagX/JRILICENSE foundation model,
targeting 2 billion parameters. No external AI model fallback or pretrained
base-model dependency.

## Phase 1 — Native foundation and provider removal
- Remove hosted model endpoints, API adapters, credentials and pretrained-model fine-tuning paths.
- Keep JagX's own API authentication separate from model inference.
- Make chat, document understanding and evaluation use the loaded JagX checkpoint only.
- Explicitly disable native modalities that do not yet have JagX-owned weights.

**Exit:** source audit shows no external model provider in the native request path; tests pass.

## Phase 2 — JagX 2B architecture and training
- Lock the 2B architecture and exact parameter-count test.
- Build BF16 training, activation checkpointing, safe memory preflight and reliable checkpoint resume.
- Implement FSDP or equivalent distributed sharding and multi-GPU support.
- Profile throughput, memory, stability and checkpoint recovery before long runs.

**Exit:** repeatable multi-GPU training on a documented hardware configuration.

## Phase 3 — Data factory
- Curate licensed, high-quality text from traceable sources.
- Deduplicate documents and near-duplicates across train/validation/test.
- Audit quality, language, PII, toxicity, contamination and source rights.
- Expand Yoruba, Hausa, Igbo, Nigerian Pidgin and other African languages with native-speaker review.
- Maintain a genuinely held-out benchmark.

**Exit:** documented data cards and stable training/evaluation manifests.

## Phase 4 — Pretraining and instruction capability
- Train from random initialization; no teacher model or external AI API.
- Track loss, throughput, token counts, checkpoint hashes and failure recovery.
- Build supervised instruction data from approved human-created examples.
- Evaluate reasoning, knowledge, coding, mathematics, instruction following and multilingual performance.
- Run red-team and safety evaluations before release.

**Exit:** model meets published thresholds on held-out tests and human review.

## Phase 5 — Native memory, planning and tools
- Build JagX-owned context management and persistent memory with privacy controls.
- Add a bounded planner that calls the native model, not another AI.
- Add local retrieval with citations and provenance.
- Gate file writes, shell, deployments, purchases and other consequential tools.

**Exit:** repeatable task success with auditable permissions and safe failure modes.

## Phase 6 — Native multimodal family
- Train JagX vision encoder and vision-language fusion from approved data.
- Train native speech recognition and speech synthesis.
- Add image OCR, PDF visual understanding and camera perception.
- Add video only after image and temporal evaluation are reliable.

**Exit:** each modality has JagX-owned weights, a model card and independent benchmarks.

## Reality check

A 2B model is not trainable on a phone or a 1–4 GB RAM laptop. The initial
training profile requires a BF16-capable CUDA GPU with at least 70 GiB free
VRAM; this is a preflight threshold, not a promise that all runs fit. Distributed
multi-GPU training is not implemented yet. The current smaller model remains
a development/test artifact, not the final target.

No date or capability claim is guaranteed before actual training and measured
results.
