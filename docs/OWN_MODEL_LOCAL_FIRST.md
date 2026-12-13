# JagX Native Intelligence Architecture

**Owner:** JagX / JRILICENSE  
**Target model:** JagX 2B Native Foundation  
**Development branch:** `jagx-2b-native-core`

## Mission

Build JagX as an independently trained AI system. The model architecture,
tokenizer, training data pipeline, weights, inference, evaluation, memory and
future modality models are JagX-owned. The native runtime has no hosted AI
provider, pretrained-model fallback, or vendor model endpoint.

## Non-negotiable principles

1. Train the foundation model from random initialization on approved data.
2. Never silently route a prompt, image, audio clip or document to another AI.
3. Do not include external AI-provider credentials or URLs in the native runtime.
4. Keep JagX application authentication separate: `X-JagX-API-Key` authenticates
   an application caller to JagX only and is never forwarded to an AI vendor.
5. Preserve data provenance, licensing, deduplication and held-out evaluation.
6. Never train on private conversations or files without explicit informed
   opt-in.
7. Tools require bounded permissions and approval for consequential actions.
8. Capability claims require reproducible benchmark evidence.

## Native system layout

```text
JagX client / local workstation
          |
JagX API authentication (optional, JagX-owned only)
          |
Native JagX inference server
          |
JagX decoder-only transformer
          |
JagX tokenizer + JagX weights
          |
JagX training pipeline
  |         |          |
audited data  evaluation  checkpoints

Local memory / retrieval / tools are separate modules with explicit access.
Native vision, audio and video models are future JagX-owned model projects.
```

## Current code foundations

- Decoder-only transformer: RMSNorm, RoPE, causal SDPA, SwiGLU, tied embeddings.
- Byte-level BPE tokenizer and audited corpus preparation.
- Deterministic multilingual corpus balancing and language-aware validation split.
- Native training, checkpointing, local inference and offline evaluation.
- Local document extraction for text, PDF, DOCX and XLSX.
- Application API authentication that is independent of model-provider credentials.

## Model target

See [JagX 2B Native Foundation](JAGX_2B_NATIVE_FOUNDATION.md) and
`configs/jagx-2b-native.json`. The configuration is a 2,013,382,656-parameter
architecture target. It is not a trained checkpoint and must not be described
as a completed or intelligent production model until training and evaluation
are finished.

## Training and release gates

- Exact architecture parameter count is unit-tested.
- 1B+ training refuses CPU execution before allocating the model.
- BF16 autocast, activation checkpointing and GPU memory preflight are present.
- The current trainer is single-GPU only; distributed FSDP/tensor parallelism
  is still required for larger production training.
- Native modality endpoints explicitly return not implemented until JagX
  trains and evaluates its own modality models.
- A release requires model card, data card, run metadata, safety tests and
  held-out evaluations.

A 2B parameter count does not guarantee reasoning, factuality, coding skill or
multilingual ability. Data quality, token volume, compute and evaluation
determine actual capability.
