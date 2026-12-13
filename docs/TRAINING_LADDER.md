# JagX Native Training Ladder

The target is a JagX-owned 2B foundation model trained from random
initialization. There is no pretrained base-model or external teacher-model
path in this project.

## Stage 1 — Verify software with a tiny model

Use the default nano configuration and synthetic corpus only to check that
tokenization, data loading, training, checkpointing, inference and evaluation
work. This is a software smoke test, not a capability milestone.

## Stage 2 — Build and audit real data

Use local text files and audited manifests. Record exact source, licence or
permission, language, hashes and preprocessing. Remove duplicates and leakage
between training, validation and held-out evaluation. Do not use private
conversation data without explicit informed opt-in.

The multilingual builder supports balanced document selection and stratified
validation. Priorities include Yoruba, Hausa, Igbo, Nigerian Pidgin and English.
See MULTILINGUAL_TRAINING.md.

## Stage 3 — Train the native 2B architecture

The architecture is configured in `configs/jagx-2b-native.json` and contains
2,013,382,656 parameters. The trainer includes BF16 autocast, activation
checkpointing and a pre-allocation GPU-memory check.

A 1B+ run is rejected on CPU. The initial experimental profile expects a
BF16-capable CUDA device and at least 70 GiB free VRAM. This does not guarantee
that every run will fit. The current trainer is single-GPU; distributed
sharding and multi-node support are still needed for scalable production runs.

Run only on suitable hardware after the full dataset is prepared:

```bash
make train-2b DATA_DIR=data/processed/multilingual
```

## Stage 4 — Evaluate before claiming capability

Track training and validation loss, perplexity, token counts, dataset and
tokenizer versions, checkpoint hashes, throughput, memory and recovery.
Evaluate held-out reasoning, mathematics, factual knowledge, coding,
instruction following and African/world languages. Use native-speaker review
and safety red-teaming.

A 2B parameter count is not evidence of intelligence. No release is production
ready until benchmark and human-review thresholds are met.

## Stage 5 — Add native capabilities

Build JagX-owned instruction tuning, planning, memory, retrieval, vision,
speech, OCR and video components. Each capability needs JagX-owned weights
where learned perception/generation is involved, plus separate evaluations.
No remote AI provider is a fallback.

The 2B configuration requires at least 40 billion training tokens before it
will allocate the model. This is a rough compute-optimal planning floor, not
a guarantee of quality. The current in-memory multilingual corpus builder
cannot yet produce this scale; build the streaming, sharded data factory first.