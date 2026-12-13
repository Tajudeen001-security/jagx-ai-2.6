# Model status — JagX Native 2B

## Target model

JagX 2B Native is the next JagX/JRILICENSE foundation-model target, trained
from random initialization with JagX-owned code and approved datasets.

| Property | Target |
|---|---:|
| Parameters | 2,013,382,656 |
| Layers | 28 |
| Hidden width | 2,048 |
| Attention heads | 16 |
| SwiGLU width | 8,192 |
| Vocabulary | 65,536 |
| Initial context | 2,048 tokens |
| Position encoding | RoPE |
| Normalization | RMSNorm |
| Output embeddings | tied |
| Training | BF16, gradient checkpointing |

Configuration: `configs/jagx-2b-native.json`.

## Status — not trained yet

The repository contains the architecture configuration and a unit test for its
calculated parameter count. It does not yet contain a trained 2B checkpoint.
The current small checkpoint is retained only for smoke tests and software
development. Do not infer capability from parameter count.

## Independence

The native runtime does not use OpenAI, Anthropic, Gemini, Claude, Qwen, Llama,
or another existing AI model as a backup, teacher or inference provider.
JagX's own application API key, where configured, authenticates access to
JagX and is never sent to another model service.

## Intended data

Only licensed or otherwise explicitly permitted data with recorded provenance.
African languages including Yoruba, Hausa, Igbo and Nigerian Pidgin are
priorities alongside broad world-language coverage. Native-speaker review is
required before claiming language quality.

## Training and evaluation still required

The training profile requires at least 40 billion audited training tokens and a BF16-capable CUDA GPU with 70 GiB free VRAM. The current in-memory corpus builder cannot produce this scale yet; a streaming data factory and distributed training implementation are required before pretraining.

- Distributed multi-GPU training and recovery.
- Large audited corpus and tokenizer evaluation.
- Full pretraining from random initialization.
- Instruction tuning on approved human-created data.
- Held-out reasoning, knowledge, mathematics, coding and multilingual tests.
- Safety, privacy, memorization and misuse evaluations.

## Limitations

Until those steps are complete, JagX 2B is an architecture target, not a
production assistant. No claim of frontier-level intelligence, factual
reliability or parity with other systems is made.
