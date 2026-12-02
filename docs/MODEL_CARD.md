# Model card — `jagx-nano-2.6m`

## Summary

`jagx-nano-2.6m` is a 3.15M-parameter decoder-only transformer trained from
scratch on a synthetic smoke-test corpus. It exists to prove that the JagX AI
2.6 stack — tokenizer, data pipeline, training loop, evaluation harness,
inference server — works end to end and is reproducible.

**It is not a frontier model and does not compete with one.** It is the first
rung of the ladder described in the README.

## Details

| | |
|---|---|
| Developed by | JagX / JRILICENSE |
| Release date | 2026-12-02 |
| Version | 2.6.0 |
| Type | decoder-only transformer (causal LM) |
| Parameters | 3,147,456 |
| Layers | 4 |
| d_model | 192 |
| Heads | 6 (head dim 32) |
| FFN | SwiGLU, d_ff = 768 |
| Norm | RMSNorm (pre-norm) |
| Positions | RoPE |
| Context | 256 tokens |
| Vocab | 4,096 |
| Precision | float32 |
| License | MIT |

## Intended use

* Reference implementation and regression baseline for the JagX AI stack.
* Verifying that training, evaluation and serving work on a given machine.
* Teaching/demonstrating a full LM pipeline.

## Out-of-scope use

* Any production question answering, coding, translation or agentic task.
* Anything requiring factual accuracy beyond the 10 facts in the training set.
* Safety-critical decisions.
* Claims of parity with GPT-class, Claude-class or any frontier model.

## Training

* Data: `synthetic` corpus, 20,000 documents, 75,470 train tokens
  (see `docs/DATA_CARD.md`).
* Objective: next-token prediction, cross-entropy.
* Optimiser: AdamW, lr 3e-3 with 100-step warmup and cosine decay to 3e-4.
* Steps: 1500, batch 16, sequence length 256.
* Hardware: 1 vCPU, CPU-only, single thread.
* Seeds: 1337 (fixed).

## Evaluation

See `docs/EVAL_RESULTS.md` for measured numbers, the exact eval set, hardware
and date. Headline: the model learns the synthetic distribution well
(low held-out perplexity) and solves in-distribution arithmetic, but it does
**not** generalise to unseen facts or open-domain questions.

## Limitations

* Trained on ~75k tokens of templated text — it has essentially no world
  knowledge.
* 256-token context.
* No instruction tuning, no RLHF, no safety tuning.
* Will produce confident nonsense outside its training distribution.
* English-only, ASCII-heavy vocabulary.

## Ethical considerations

The model is too small to be useful for harm, but the *stack* is not: anyone
can point `--source file` at a real corpus and train a larger model. Data
filtering, PII removal and safety evaluation are **not** implemented here and
must be added before any real deployment. See `docs/WHAT_IS_NOT_DONE.md`.
