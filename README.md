# JagX AI 2.6

A complete, runnable language-model stack: data pipeline, tokenizer, training,
evaluation harness, inference server and demo UI — built by JagX / JRILICENSE.

**Read this first:** the model shipped in this repo is `jagx-nano-2.6m`, a
**3.15M-parameter** baseline trained from scratch on a synthetic smoke-test
corpus. It is a *working end-to-end stack*, not a frontier model. Everything
needed to scale it up (real corpus, LoRA fine-tune of an open base, GPU
training) is in the repo and documented. See
[`docs/WHAT_IS_NOT_DONE.md`](docs/WHAT_IS_NOT_DONE.md) for the honest gap list.

---

## Quick start

```bash
make install     # pinned deps
make pipeline    # data -> train -> eval, end to end
make serve       # http://localhost:8000  (demo UI at /)\npython -m jagx.local --doctor  # inspect your laptop\npython -m jagx.local --chat    # offline local terminal chat
```

Or step by step:

```bash
python -m jagx.prepare --source synthetic --out data/processed
python -m jagx.train   --config configs/nano.json --data-dir data/processed
python -m jagx.benchmark --adapter jagx
python -m jagx.cli "Question: What is 17 + 25?
Answer:"
```

## Architecture

```
jagx/
  config.py     ModelConfig / TrainConfig (JSON-serialisable, saved with checkpoints)
  runtime.py    thread control for constrained containers
  tokenizer.py  byte-level BPE, pure Python, exact UTF-8 round-trip
  data.py       corpus sources, cleaning, tokenizer training, uint16 shards, batching
  model.py      decoder-only transformer: RMSNorm + RoPE + causal SDPA + SwiGLU
  train.py      AdamW, cosine LR + warmup, grad clip, eval, checkpointing
  evaluate.py   metrics + adapters (jagx / HF / OpenAI-compatible)
  benchmark.py  CLI that runs the eval set against any adapter
  finetune.py   LoRA fine-tune of an open-weight base (the scale-up path)
  server.py     FastAPI: /health /v1/models /v1/completions /v1/chat + demo UI
  cli.py        command-line inference
eval/
  jagx_eval_v1.json   fixed, versioned eval set
  results/            benchmark output (JSON, one file per run)
tests/                Automated tests: tokenizer, model, data, scoring, server, local tools and more
```

### Model

| Property | Value |
|---|---|
| Architecture | decoder-only transformer, pre-norm |
| Norm | RMSNorm |
| Positions | RoPE (rotary) |
| Attention | multi-head causal, `F.scaled_dot_product_attention` |
| FFN | SwiGLU |
| Params | 3,147,456 |
| Layers / d_model / heads | 4 / 192 / 6 |
| Context | 256 tokens |
| Vocab | 4,096 (byte-level BPE + 3 specials) |
| Tied embeddings | yes |

### Training

AdamW ($$\beta_1=0.9, \beta_2=0.95$$), weight decay 0.1 on matrices only,
gradient clipping at 1.0, linear warmup then cosine decay to 10% of peak LR.
Seeds are fixed; `model_config.json` and `train_config.json` are written next to
every checkpoint so a run is reproducible from the artefacts alone.

## Evaluation

The harness reports **exact-match**, **contains** and **perplexity** on a fixed
eval set (`eval/jagx_eval_v1.json`, version 1.1.0). Baselines are pluggable:

```bash
# local model
python -m jagx.benchmark --adapter jagx

# open-weight baseline (needs requirements-hf.txt + weights)
python -m jagx.benchmark --adapter hf --model-id Qwen/Qwen2.5-0.5B-Instruct

# any OpenAI-compatible endpoint
python -m jagx.benchmark --adapter openai \
  --base-url https://api.openai.com/v1 --model gpt-4o-mini --api-key $OPENAI_API_KEY
```

A baseline that cannot run on the current machine is recorded as
`status: "unavailable"` with the reason. It is never skipped silently and never
given an invented score.

**Measured results are in [`docs/EVAL_RESULTS.md`](docs/EVAL_RESULTS.md)**,
with the exact eval set, hardware and date.

## Scaling up — the realistic ladder

A 2.6-class model cannot be trained from scratch on a laptop. The honest path:

1. **This repo** — proves the whole stack works end to end (done).
2. **LoRA fine-tune an open base** on your own data:
   ```bash
   pip install -r requirements-hf.txt && pip install datasets
   python -m jagx.finetune --base Qwen/Qwen2.5-0.5B-Instruct \
       --data data/sft.jsonl --out runs/jagx-lora
   ```
   Needs ~8 GB RAM for a 0.5B base; a GPU makes it fast.
3. **Full fine-tune / continued pre-training** on rented GPUs (A100/H100) with
   a real corpus. The training loop here is the reference implementation; at
   scale you would swap in FSDP/DeepSpeed and a proper tokenizer.

## Data

See [`docs/DATA_CARD.md`](docs/DATA_CARD.md). The default corpus is generated
locally and deterministically — no downloads, no licensing questions, fully
reproducible. Point `--source file` or `--source hf` at a real corpus to train
on real text.

## Model card

See [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

## Tests

```bash
make test    # 24 tests
```

CI (`.github/workflows/ci.yml`) runs the tests plus a 20-step smoke train and a
smoke eval on every push.

## License

MIT — see [`LICENSE`](LICENSE). Copyright (c) 2026 JagX / JRILICENSE.


## JagX Intelligence direction

JagX AI 2.6 is the foundation repository for the broader **JagX Intelligence** initiative. The existing nano model and training stack remain the reproducible baseline while new capabilities are introduced incrementally through modular interfaces.

Project documents:
- [System architecture](docs/ARCHITECTURE.md)
- [Engineering roadmap](docs/ROADMAP.md)
- [Safety, data and governance](docs/SAFETY_AND_GOVERNANCE.md)
- [Initial repository audit](docs/REPO_AUDIT.md)

The current nano checkpoint is an experimental smoke-test model, not a frontier assistant. New model capability claims must be supported by versioned, reproducible evaluations. Existing training and inference functionality is preserved while the platform evolves.
\n\n## Run locally on your laptop\n\nJagX includes a loopback-only local runner for Windows, macOS and Linux. Follow [the local installation guide](docs/LOCAL_INSTALL.md) to install dependencies, prepare the local checkpoint, run the hardware check, start offline terminal chat or launch the local browser server. Hosted intelligence and web research remain optional remote features. The included nano checkpoint is a smoke-test model, not a capable general assistant.\n

## Independent JagX model — local-first

JagX's core training and inference path is designed to run on your own computer without an AI provider API key. The model architecture, tokenizer, training loop, weights and local inference runtime are part of this repository. Provider integrations and internet research are optional add-ons; they are not the source of the core model's intelligence.

Train the smoke-test corpus locally:

```bash
make install
make pipeline
```

Train from text files already on your computer:

```bash
make local-train CORPUS="data/my_corpus.txt data/yoruba_corpus.txt"
```

Then use `make local-chat` or `make local-serve`. For a larger from-scratch experiment, run `python -m jagx.prepare --source file --input data/corpus.txt --out data/jagx_corpus` followed by `make train-laptop DATA_DIR=data/jagx_corpus`. See the [training ladder](docs/TRAINING_LADDER.md), [independent local model plan](docs/OWN_MODEL_LOCAL_FIRST.md) and [laptop guide](docs/LOCAL_INSTALL.md).

**Important:** the included nano model is only a pipeline test. Real JagX capability requires large, carefully curated and legally usable datasets, larger model configurations, substantial compute and rigorous evaluations. The goal is independence; the current checkpoint is not yet the finished assistant.


## Local Developer Mode

Create starter projects without internet access using `make dev-web NAME=my-site` or `make dev-python NAME=my-tool`. Inspect and read files safely with `python -m jagx.devkit --workspace projects tree` and `python -m jagx.devkit --workspace projects/my-site read index.html`. See [Developer Mode](docs/DEVELOPER_MODE.md). This is offline workspace tooling; the current nano model is not yet a reliable autonomous coding assistant.


## Local workstation tools

JagX can inspect installed local developer and creative tools with
`make workstation-tools`. The first FFmpeg adapter supports approved video
probing, trimming, conversion, audio extraction and resizing. HTTPS downloads
require approval for the exact host and are limited to 100 MB by default.
See [docs/WORKSTATION_TOOLS.md](docs/WORKSTATION_TOOLS.md). Arbitrary
model-generated shell commands are not executed.


Create a basic offline Godot 4 game with `make game-godot NAME=african-adventure`. See [the workstation guide](docs/WORKSTATION_TOOLS.md).
