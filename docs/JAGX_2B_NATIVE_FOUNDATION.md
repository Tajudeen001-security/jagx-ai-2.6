# JagX 2B Native Foundation Model

## Non-negotiable product direction

JagX 2B is a JagX/JRILICENSE-owned foundation model trained from random
initialization on approved data. It does not load, call, route to, or fall back
to OpenAI, Anthropic, Google Gemini, Claude, Qwen, Llama, or another pre-existing
AI model. No hosted-model endpoint or external AI-provider credential is part
of the native inference path.

The only API credential accepted by the native server is an optional JagX
application-access credential (`JAGX_API_KEYS` or the legacy
`JAGX_API_ACCESS_KEY`). It authenticates a caller to JagX's own API and is
never forwarded to a model vendor. Internet search credentials are not model
credentials; search is not enabled as a model fallback in the native server.

## Architecture target

The checked-in configuration is `configs/jagx-2b-native.json`.

| Component | Target |
|---|---:|
| Parameters | 2,013,382,656 |
| Vocabulary | 65,536 |
| Hidden width | 2,048 |
| Transformer blocks | 28 |
| Attention heads | 16 |
| SwiGLU intermediate width | 8,192 |
| Context window, initial | 2,048 tokens |
| Position encoding | RoPE |
| Normalization | RMSNorm |
| Output embeddings | tied |
| Training precision | BF16 autocast |
| Activation memory | gradient checkpointing |

The count is calculated from the current JagX decoder architecture and is
covered by a test. If the architecture changes, the test and model card must
change with it. A parameter count is not a quality score.

## Training reality and hardware gate

A 2.013B model is not trainable on a 4 GB phone or a 1 GB RAM container. The
training profile requires a CUDA GPU that supports BF16 and at least 70 GiB of
free VRAM for this initial single-GPU experimental path. This is a conservative
preflight gate, not a guarantee that every workload will fit. Full-scale
production training will need a distributed sharding implementation, multiple
high-memory GPUs, checkpoint storage, and a measured throughput/cost plan.

The trainer now moves batches to the selected device, supports BF16 autocast,
and uses activation checkpointing when enabled. It rejects 1B+ CPU runs before
allocating the model. The current trainer is not yet FSDP, tensor-parallel, or
multi-node training. Do not launch the 2B config on an unsupported machine.

## Data and training policy

- Train from scratch; no pretrained model weights or teacher-model API.
- Use auditable, licensed datasets with source, language, rights and SHA-256
  provenance.
- Deduplicate across splits and keep a truly held-out evaluation set.
- Prioritize English, Yoruba, Hausa, Igbo and Nigerian Pidgin, then expand to
  other African and world languages when qualified data is available.
- Use human/native-speaker review for language, reasoning, coding, factuality,
  safety and cultural quality.
- Do not use private user conversations for training without explicit,
  informed opt-in.
- Record every run's configuration, dataset manifests, tokenizer version,
  checkpoint hash, validation curves and benchmark results.

## Native capability roadmap

The text foundation comes first. Native vision, OCR, audio perception,
speech generation and video understanding will each require JagX-owned
architectures/weights and independent evaluation. Until those exist, their
server endpoints return an explicit not-implemented response. They do not
silently call a hosted model.

Memory, retrieval, planning and tool execution must operate around the JagX
model with explicit permissions and bounded execution. Tools and web retrieval
are not substitute language models.

## Current status

- [x] Set the 2B target architecture and exact parameter-count test.
- [x] Add BF16, activation-checkpointing and GPU-memory preflight foundations.
- [x] Remove hosted model inference from the API server.
- [ ] Remove all dormant external-model adapters and pretrained-model paths.
- [ ] Run the full test suite on this branch.
- [ ] Build scalable distributed training and checkpoint resume.
- [ ] Curate and audit a large, legally usable training corpus.
- [ ] Train the first complete JagX 2B checkpoint.
- [ ] Evaluate and iterate before claiming production intelligence.

**Important:** this repository change defines the target architecture and
removes the server's external-model fallback. It does not mean a 2B checkpoint
has already been trained.
## Training data volume

The 2B profile now refuses to start unless the audited training shard contains
at least 40 billion tokens. This is a planning floor aligned with the rough
20-tokens-per-parameter compute-optimal heuristic; it is not a guarantee of
quality or a substitute for held-out evaluation. The configured 310,000 steps
at batch 1 × 64 accumulation × 2,048 sequence length process approximately
40.6 billion training tokens.

The current multilingual builder is still a small, in-memory preparation tool
and cannot yet construct a 40B-token corpus. A streaming, sharded data factory
with provenance, deduplication and quality filtering must be completed before
the 2B training command can pass its data-volume gate. Token shards are now
memory-mapped during training to avoid loading the entire corpus into RAM.
