# Run and train JagX Intelligence locally

The JagX-owned training and inference core runs on your own computer. It does not require an AI provider API key, cloud AI account or internet connection once Python dependencies and your local datasets are available.

## Supported desktop systems

- Windows 10/11 (64-bit)
- macOS (Apple Silicon or Intel; CPU mode)
- Linux (64-bit)

Python 3.11 is recommended. Use a terminal in the cloned repository.

## 1. Install software once

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### macOS / Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

PyTorch wheels vary by OS and hardware. If the pinned wheel is unavailable, install a compatible official PyTorch build first, then install the remaining requirements. GPU acceleration is optional; CPU mode is supported.

## 2. Check the laptop

```bash
python -m jagx.local --doctor
```

This reports operating system, CPU threads, available memory, free disk and whether local model files exist. Hardware guidance is approximate; model size, context length, memory use and GPU/VRAM all matter.

## 3. Train JagX locally

### A. Verify the complete pipeline

This creates a small synthetic smoke-test corpus, trains the included nano configuration and evaluates the result:

```bash
make pipeline
```

This is a technical test only. The tiny model is not a capable general assistant.

### B. Train on your own local text

Put text files you have the rights to use into a local folder. For example:

```bash
make local-train CORPUS="data/my_corpus.txt data/yoruba_corpus.txt data/hausa_corpus.txt"
```

The command learns a tokenizer from those files, creates local training/validation shards and trains the JagX model using the selected config. It does not upload your corpus. You can choose another training config with `CONFIG=...` and another output data directory with `DATA_DIR=...`.

You can also run each step separately:

```bash
python -m jagx.prepare --source file --input data/my_corpus.txt --out data/processed
python -m jagx.train --config configs/nano.json --data-dir data/processed
```

Use only datasets you are legally allowed to use. Keep personal/private records out unless you have explicit permission and have handled consent, privacy and sensitive information appropriately. Dataset quality matters more than simply collecting a large amount of text.

## 4. Run your trained model

Interactive terminal:

```bash
make local-chat
```

Local browser/API:

```bash
make local-serve
```

Open http://127.0.0.1:8000 on the same computer. Stop with Ctrl+C. The local runner binds only to loopback and refuses public/LAN binding.

## 5. Offline boundary

- Local training, tokenization, checkpointing, evaluation and supported local text inference use JagX code and local files.
- No provider API key is required for those core tasks.
- Optional web search, remote provider adapters and hosted multimodal endpoints are separate integrations. They are not offline capabilities and must not be silently used as fallbacks.
- Once dependencies and datasets are installed, disconnecting from the internet should not stop the core local workflow.

## 6. What this does not mean yet

The current approximately 3.15M-parameter nano checkpoint was trained on synthetic smoke-test data. It demonstrates that the pipeline runs; it does not provide broad knowledge, robust reasoning or production assistant quality. Training a competitive large model from scratch requires much larger legally usable datasets, larger configurations, significant GPU compute, careful data engineering and rigorous evaluations. A laptop is suitable for small experiments and incremental training, not frontier-scale pretraining.

Native local vision, speech and other modalities require their own JagX model weights and local runtimes. A feature that currently calls a remote provider must not be advertised as fully local until that replacement is implemented and tested.
