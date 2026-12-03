# Repository audit — JagX AI 2.6

**Audit date:** 2026-12-03  
**Audited ref:** `main` at `be4aae6aa522aabe05e1b22c6e728714b24227f4`  
**Audit type:** read-only source and documentation review

## Repository status

The repository is public, active (not archived), and the connected GitHub account has push/admin permissions. The default branch is `main`. The repository contains a compact Python training/inference stack, tests, CI configuration and documentation.

## What exists

- `jagx/tokenizer.py`: byte-level BPE tokenizer.
- `jagx/data.py`, `jagx/prepare.py`: synthetic/file/Hugging Face data preparation and token shards.
- `jagx/model.py`: decoder-only transformer using RMSNorm, RoPE, causal SDPA and SwiGLU.
- `jagx/train.py`: training and checkpoint loop.
- `jagx/finetune.py`: LoRA fine-tuning path for an open-weight model.
- `jagx/evaluate.py`, `jagx/benchmark.py`: evaluation adapters and benchmark CLI.
- `jagx/server.py`: FastAPI health, model listing, completion and chat endpoints.
- `jagx/static/index.html`: basic demo UI.
- `tests/`: tokenizer, model, data/evaluation and server tests.
- `.github/workflows/ci.yml`: test, smoke-train and smoke-evaluation workflow.

## Verified from repository documentation (not independently rerun in this audit)

- The bundled `jagx-nano-2.6m` model has 3,147,456 parameters.
- The model was trained from scratch on approximately 75,470 tokens of synthetic data.
- The context length is 256 tokens.
- The repository documents 24 tests and local smoke-pipeline success.
- The LoRA path, GPU training, public deployment and remote-provider benchmarks are explicitly documented as not yet verified or not yet run.

## Important gaps before broader deployment

1. No production model gateway/provider registry.
2. No task orchestrator or specialist-agent runtime.
3. No durable, access-controlled user memory.
4. No tool permission/approval framework.
5. Real-corpus filtering, deduplication, PII controls and licence validation are not implemented.
6. No broad multilingual, vision, audio or video stack.
7. The evaluation set is a small smoke-test suite, not a frontier benchmark.
8. The API is a local inference demo and lacks a production authentication, rate-limit and abuse-control layer.
9. Streaming, batching, KV cache and quantized inference are not implemented.
10. The CI workflow definition has not been independently verified as passing on GitHub Actions.

## Preservation decisions

Keep the current tokenizer, nano model, training loop, data pipeline, benchmark harness, API and tests as a reproducible baseline. Do not delete or rewrite them merely because they are small.

Add new capabilities behind separate interfaces and tests. Any future removal must identify the obsolete path, prove that no supported workflow depends on it, and retain a rollback path.

## First implementation sequence

1. Re-run CI and record a baseline.
2. Add a provider contract and model gateway with a local adapter first.
3. Add an optional remote OpenAI-compatible adapter with server-side secrets and strict timeouts/limits.
4. Add bounded orchestration and policy enforcement before tool execution.
5. Expand evaluation before claiming improved capability.
