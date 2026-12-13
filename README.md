# JagX AI — Native 2B Foundation

JagX AI is the independent foundation-model project built by JagX and JRILICENSE. Its direction is a **2-billion-parameter model trained from random initialization** using JagX-owned architecture, tokenizer, training code, model weights and evaluation.

**No external AI model is used as a backup, teacher, inference provider or fallback.** The native server has no OpenAI, Anthropic, Gemini, Claude, Qwen, Llama or other hosted-model adapter. The former provider adapters and pretrained-model fine-tuning path have been removed.

## Honest current status

- The 2B architecture target is defined and parameter-count tested.
- The target contains **2,013,382,656 parameters**.
- BF16 autocast, activation checkpointing and a high-memory GPU preflight are implemented in the training foundation.
- The native API uses only a locally loaded JagX checkpoint.
- The current small checkpoint remains a development/smoke-test artifact.
- **The 2B model has not yet been trained.** The repository does not claim that it is already a capable or production-ready assistant.
- Multi-GPU distributed training, large-scale data curation and full pretraining remain outstanding.

See [the 2B foundation plan](docs/JAGX_2B_NATIVE_FOUNDATION.md), [architecture](docs/ARCHITECTURE.md), [roadmap](docs/ROADMAP.md), and [model card](docs/MODEL_CARD.md).

## Native 2B architecture target

| Component | Configuration |
|---|---:|
| Parameters | 2,013,382,656 |
| Transformer blocks | 28 |
| Hidden width | 2,048 |
| Attention heads | 16 |
| SwiGLU intermediate width | 8,192 |
| Vocabulary | 65,536 |
| Initial context | 2,048 tokens |
| Position encoding | RoPE |
| Normalization | RMSNorm |
| Output embeddings | tied |
| Training precision | BF16 autocast |
| Activation memory | gradient checkpointing |

Configuration: `configs/jagx-2b-native.json`.

## Hardware reality

A 2B model cannot be trained on an ordinary phone, a 1 GB RAM container or a low-memory laptop. The initial single-GPU experimental profile requires a BF16-capable CUDA GPU with at least **70 GiB of free VRAM**. That is a preflight threshold, not a guarantee that every run will fit. Production training still needs distributed multi-GPU sharding, reliable checkpoint recovery, a large licensed corpus and measured compute planning.

The trainer refuses 1B+ CPU runs before allocating the model. Do not run the 2B configuration on an unsupported machine.

## Quick start — software smoke test only

```bash
make install
make test
make pipeline
make serve
```

The default `make pipeline` uses the small development configuration. It does not train the 2B target.

Train the 2B target only on qualified GPU hardware after preparing a suitable audited corpus:

```bash
make train-2b DATA_DIR=data/processed/multilingual
```

The GPU and BF16 checks run before model allocation.

## Multilingual data pipeline

The corpus builder accepts audited manifests and prepares balanced language shards. Initial priorities include Yoruba (`yo`), Hausa (`ha`), Igbo (`ig`), Nigerian Pidgin (`pcm`) and English (`en`).

```bash
make multilingual-data MANIFESTS="data/manifests/yoruba.json data/manifests/hausa.json data/manifests/igbo.json" DATA_DIR=data/processed/multilingual VOCAB_SIZE=65536
```

Read [multilingual training](docs/MULTILINGUAL_TRAINING.md). Dataset sources must have clear rights and provenance; public availability alone does not grant permission to train on a corpus.

## Native API and independence

- `/v1/completions` and `/v1/chat` call the locally loaded JagX model.
- `/v1/intelligence/chat`, text document analysis, PDF text extraction and DOCX/XLSX analysis also use that local checkpoint.
- Vision, OCR, audio transcription, speech generation and scanned-PDF OCR return an explicit not-implemented response until JagX has its own trained modality models. They do not call external AI.
- `X-JagX-API-Key`, when enabled, is only application access control for JagX's own API. It is not a model-provider credential and is never forwarded.

## Code layout

- `jagx/model.py` — JagX decoder-only transformer.
- `jagx/tokenizer.py` — byte-level BPE tokenizer.
- `jagx/data.py` — corpus splitting, tokenization and shards.
- `jagx/multilingual.py` — audited, language-balanced dataset preparation.
- `jagx/train.py` — native training, BF16, checkpointing and GPU preflight.
- `jagx/evaluate.py` — offline evaluation of JagX checkpoints only.
- `jagx/server.py` — native-only inference API.
- `jagx/memory/` — local memory foundations.
- `jagx/policy/` — policy and tool-safety foundations.
- `jagx/devkit.py` and `jagx/workstation.py` — offline developer/workstation tools.

## Testing

```bash
make test
```

Tests cover the model, tokenizer, dataset audit, multilingual splitting, native API and local document handling. Passing tests verifies software behavior, not the intelligence of an untrained 2B architecture.

## Related project documentation

- [JagX 2B native foundation](docs/JAGX_2B_NATIVE_FOUNDATION.md)
- [System architecture](docs/ARCHITECTURE.md)
- [Engineering roadmap](docs/ROADMAP.md)
- [Multilingual training](docs/MULTILINGUAL_TRAINING.md)
- [Data card](docs/DATA_CARD.md)
- [Safety and governance](docs/SAFETY_AND_GOVERNANCE.md)
- [Local installation](docs/LOCAL_INSTALL.md)
- [Developer Mode](docs/DEVELOPER_MODE.md)
- [Workstation tools](docs/WORKSTATION_TOOLS.md)

**Data-volume gate:** the 2B profile requires at least 40 billion audited
training tokens before it will allocate model weights. The current multilingual
builder is still a small in-memory preparation tool; the scalable streaming
data factory is a required next milestone. A 2B run is intentionally blocked
until that dataset exists.

## License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 JagX / JRILICENSE.
**Data-volume gate:** the 2B profile requires at least 40 billion audited
training tokens before it will allocate model weights. The current multilingual
builder is still a small in-memory preparation tool; the scalable streaming
data factory is a required next milestone. A 2B run is intentionally blocked
until that dataset exists.