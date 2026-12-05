# JagX from-scratch training ladder

JagX's training code can train the model from random initialization using local text datasets. These presets are starting points, not claims that the resulting model is already capable.

## Presets

| Config | Approximate scale | Intended use |
|---|---:|---|
| `configs/nano.json` | 3.15M parameters | CI and pipeline smoke tests |
| `configs/jagx-laptop-12m.json` | 12.2M parameters | Small local experiments and early corpus learning |

The 12M preset uses a 384-wide, 6-layer decoder with 512-token context. Its micro-batch is small and gradient accumulation increases the effective batch size. CPU training will be slow; use a compatible PyTorch GPU build and change `device` to `cuda` only when a supported NVIDIA GPU is available. Do not assume GPU memory is sufficient without measuring it.

## Prepare a real local corpus

Use plain UTF-8 text files that you have permission to use. Keep training and validation content representative, remove duplicates and corrupted files, and exclude private or sensitive material unless there is explicit lawful permission to process it.

Example:

```bash
python -m jagx.prepare --source file --input data/corpus/*.txt --out data/jagx_corpus --vocab-size 4096
```

The shell expands the file pattern before passing paths to the CLI. On Windows PowerShell, list the files explicitly or use a PowerShell expansion expression.

## Start a JagX-owned training run

```bash
python -m jagx.train --config configs/jagx-laptop-12m.json --data-dir data/jagx_corpus
```

The model starts from random weights; no hosted model or API key is involved. Checkpoints, model configuration, training configuration, loss history and summary are written under `runs/jagx-12m`.

To run a short experiment first:

```bash
python -m jagx.train --config configs/jagx-laptop-12m.json --data-dir data/jagx_corpus --max-steps 100
```

Do not overwrite valuable runs. Change `out_dir` in a copied config for each experiment, and back up checkpoints before changing training code.

## What determines capability

Parameter count alone does not make a capable assistant. Capability depends on high-quality and diverse tokens, tokenizer coverage, model architecture, training duration, curriculum, instruction tuning, preference data, safety evaluation and sufficient compute. The 12M preset is an engineering experiment, not a ChatGPT-equivalent system. Larger-scale pretraining will require multi-GPU infrastructure and a carefully governed corpus.

## Offline guarantee

The `file` corpus source, tokenizer, model initialization, training loop, checkpointing and local inference are all local operations. Do not select the optional `hf` dataset source if the machine must remain offline. The core training process does not call model-provider APIs.
