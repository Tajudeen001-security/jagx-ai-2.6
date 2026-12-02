# What is not done yet

This file exists so nobody has to guess. Every claim in the README is either
backed by a command you can re-run or listed here as a gap.

## Not trained

* **No 2.6-class model exists.** "JagX AI 2.6" is the name of the *stack*, not
  a parameter count. The shipped model is `jagx-nano-2.6m` at **3.15M
  parameters**, trained from scratch on ~75k tokens of synthetic text.
* **No training on a real corpus.** The default corpus is generated locally.
  `--source file` and `--source hf` are implemented and tested for the file
  path, but no real dataset has been run through them in this repo.
* **No instruction tuning, RLHF, DPO or safety tuning.**
* **No LoRA fine-tune has been executed.** `jagx/finetune.py` is written and
  its dependency path is documented, but it was not run here: this machine has
  1 vCPU / 2 GB RAM and no GPU, and downloading a base model plus training it
  does not fit. It is untested code — treat it as a starting point, not a
  verified result.

## Not verified

* **GPU training.** The training loop is device-agnostic (`--device cuda`) but
  has only been run on CPU. Mixed precision, FSDP and multi-GPU are not
  implemented.
* **The GitHub Actions workflow** (`.github/workflows/ci.yml`) has not been
  executed on GitHub's runners. The same commands were run locally and pass.
* **Live deployment.** The FastAPI server was verified locally with
  `TestClient` and a real HTTP call; it has not been deployed to a public host.
* **The demo UI** was served and fetched successfully, but not opened in a
  real browser in this environment.
* **Baseline numbers for open-weight models.** The `hf` and `openai` adapters
  are implemented but were not run — no weights and no API key were available.
  `docs/EVAL_RESULTS.md` records them as `unavailable` rather than inventing
  numbers.

## Not implemented

* **Data filtering.** No deduplication, PII scrubbing, toxicity filtering or
  copyright checks. Required before training on any real corpus.
* **A production tokenizer.** The BPE here has no regex pre-tokenisation and no
  normalisation; it is correct but not competitive with SentencePiece/tiktoken
  on compression ratio.
* **Long context.** 256 tokens. RoPE scaling / YaRN is not implemented.
* **KV cache.** Generation recomputes the full prefix each step — correct but
  slow. Fine for a 3M model, not for anything larger.
* **Quantisation, batching, streaming responses** in the server.
* **Evaluation breadth.** The eval set is 35 hand-written items. It is a smoke
  test, not MMLU/HellaSwag/HumanEval. No public benchmark has been run.
* **Reproducibility across hardware.** Seeds are fixed and configs are saved,
  but bit-exact reproduction across different CPUs/GPUs is not guaranteed.

## What *is* verified

Run these yourself:

```bash
make test        # 24 tests pass
make pipeline    # data -> train -> eval completes
make serve       # server answers /health and /v1/completions
```

See `docs/EVAL_RESULTS.md` for the measured numbers and the exact commands.
