# What Is Not Done Yet

## 2B model
- The 2,013,382,656-parameter JagX architecture is configured and tested.
- No trained 2B checkpoint exists yet.
- Full from-scratch pretraining, large-scale data curation and held-out
  evaluation remain outstanding.
- The current training implementation is single-GPU; distributed FSDP or
  equivalent sharding and multi-node recovery are not implemented.

## Data and capability
- Large licensed multilingual corpora still need to be curated, audited and
  deduplicated.
- Yoruba, Hausa, Igbo, Nigerian Pidgin and other languages require native-speaker
  evaluation and enough high-quality data.
- Instruction tuning, reasoning, coding, mathematics, factuality and safety
  evaluations remain outstanding.
- The existing small checkpoint is only a software smoke-test artifact.

## Native multimodal models
- JagX-owned vision, OCR, speech recognition, speech synthesis and video
  weights have not been trained.
- Their API endpoints explicitly return HTTP 501. They do not use external AI
  providers as a temporary replacement.

## Native reasoning and agents
- The former provider-backed agents and orchestration were removed.
- A JagX-native planner, bounded reasoning loop, tool selection and approval
  workflow still need to be implemented.

## Verification
- Run the full test suite on the native-only branch.
- Review all dependencies, environment variables, docs and UI for stale
  provider references.
- Validate the GPU preflight and checkpoint recovery on actual supported
  hardware before attempting a long 2B run.

- The 40B-token audited pretraining corpus and scalable streaming/sharded
  corpus factory are not yet available. The 2B trainer blocks until the
  configured minimum token volume is met.