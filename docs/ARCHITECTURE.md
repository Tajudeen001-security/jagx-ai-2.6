# JagX Intelligence — System Architecture

**Product principle:** JagX-owned models are the default and independent core. Hosted providers are optional integrations, never a runtime requirement.
**Repository:** `Tajudeen001-security/jagx-ai-2.6`
**Development branch:** `jagx-intelligence-foundation`

## 1. Mission

Build JagX Intelligence as an independently trainable and locally runnable AI system by JagX and JRILICENSE. The long-term objective is to own the model architecture, tokenizer, training data pipeline, model weights, inference runtime, evaluation and multimodal capabilities.

The project must measure capability honestly. A small smoke-test model is not a general assistant, and no release may claim frontier-level performance without independent, reproducible evaluation.

## 2. Non-negotiable core principles

1. **JagX-owned core:** the default assistant uses JagX architecture, tokenizer, weights and inference code. It must not silently call another AI provider.
2. **Offline-first:** after software dependencies, datasets and model files are installed, local training and supported inference must work without internet access.
3. **No API-key requirement:** core training, checkpoint management, local chat and local evaluation must not require an API key, cloud account or hosted AI service.
4. **Optional integrations are isolated:** web search, hosted providers and remote services may be offered as explicitly enabled add-ons. They must never be required for core operation and must be clearly identified when data leaves the device.
5. **Reproducible training:** record model configuration, tokenizer, dataset provenance, licence, transformations, seed, hardware and evaluation results for every run.
6. **Privacy by design:** do not train on private user conversations or files without explicit, informed permission. Support dataset inspection, exclusion and deletion.
7. **Human authority:** agents use least-privilege tools; external writes, purchases, deployments and physical actions require explicit approval.
8. **Evidence before claims:** every model release includes model card, data card, evaluation report and limitations.
9. **Low-cost progression:** begin with laptop CPU training and small experiments; add GPU/distributed training when the dataset and model size justify it.

## 3. Independent local architecture

```text
Local desktop / laptop / mobile client
                 |
       JagX local application
                 |
      Local policy + orchestration
          /       |        \
    Local memory  Local tools  Local retrieval
          \       |        /
           JagX model runtime
                  |
       JagX tokenizer + weights
                  |
       JagX-owned training pipeline
          /          |          \
    Local datasets  Evaluation  Checkpoints

Optional, separately enabled integrations:
internet search / remote sync / hosted model adapters
```

The offline core must continue to function when every optional integration is disabled or unavailable.

## 4. Existing foundation to preserve

The repository currently contains:
- A decoder-only transformer implemented in `jagx/model.py`.
- A pure-Python byte-level BPE tokenizer.
- Local corpus preparation and uint16 token shards.
- PyTorch training with AdamW, evaluation, checkpoint saving and resume support.
- Local CLI and FastAPI inference routes.
- Optional provider adapters, orchestration, policy, memory and multimodal interfaces.

The included `jagx-nano-2.6m` checkpoint is approximately 3.15M parameters and was trained on synthetic smoke-test data. It proves that the engineering pipeline can run; it is not a useful general-purpose assistant.

## 5. Core service boundaries

### JagX model and inference
Owns model definitions, checkpoint loading, tokenization, generation and local health reporting. Local chat must call this runtime directly.

### JagX training
Owns tokenizer training, dataset preparation, pretraining, continued pretraining, fine-tuning, checkpoint/resume and experiment metadata. Training from scratch must not depend on a hosted model.

### Local knowledge and memory
Use local files and local storage by default. User memory is distinct from training data. No automatic ingestion of private conversations into training.

### Orchestration and tools
Run local tools through explicit permissions, bounded execution and audit records. Internet tools are optional and disabled in offline mode.

### Optional provider adapters
Keep provider adapters behind an explicit opt-in boundary. They may support comparisons or temporary integrations, but they must not be the default model, a hidden fallback or a prerequisite for any core feature.

### Evaluation
Version evaluation sets and record model hash, tokenizer, prompt template, decoding settings, hardware, dataset version and raw results. Compare only compatible runs.

## 6. Training and capability ladder

1. Verify the end-to-end local tokenizer, data, train, checkpoint and inference pipeline.
2. Build high-quality, licensed JagX-owned datasets, with strong African language and cultural coverage alongside broad general knowledge and reasoning.
3. Train progressively larger JagX models from scratch as available hardware permits.
4. Add continued pretraining and supervised fine-tuning using locally prepared datasets.
5. Add preference optimization only after high-quality reviewed preference data exists.
6. Build native JagX vision, speech, OCR and other modalities with local weights and runtimes; do not label remote provider calls as native local capabilities.
7. Scale training across GPUs only when profiling shows that laptop-scale experiments are no longer sufficient.

A laptop can train small experiments and fine-tune suitably sized models. It cannot realistically train a competitive large language model from scratch. Larger capability requires substantially more clean tokens, compute, engineering and evaluation; that does not change the independence goal.

## 7. Release gates

A feature is not production-ready until:
- It works with optional providers disabled if it is part of the offline core.
- Tests cover normal, invalid and adversarial inputs.
- Permissions are checked locally and server-side where applicable.
- No secrets or private data are logged.
- Offline and network behavior are explicit.
- Training data provenance and model limitations are documented.
- A human reviewer approves high-impact capability changes.
