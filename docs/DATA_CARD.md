# Data card — JagX AI 2.6

## Default corpus: `synthetic`

The shipped baseline is trained on a corpus generated locally by
`jagx.data.synthetic_corpus()`. It is **not** scraped, downloaded or licensed
from a third party.

| Property | Value |
|---|---|
| Source | generated in-process, deterministic |
| Generator | `jagx/data.py::synthetic_corpus` |
| Seed | 1337 (configurable) |
| Documents | 20,000 |
| Composition | 50% arithmetic with worked answers, 25% factual QA, 25% templated prose |
| Train tokens | 75,470 |
| Val tokens | 4,066 (5% held out) |
| Tokenizer | byte-level BPE, 4,096 vocab, trained on the train split only |
| Shard format | `uint16` little-endian, `train.bin` / `val.bin` |

### Why synthetic

It makes the entire pipeline reproducible offline: no network, no dataset
licence, no PII, no copyright question, and identical numbers on any machine.
It is a **smoke-test corpus** — it teaches arithmetic and a handful of facts,
nothing more. Do not read capability claims into it.

### Known limitations

* Vocabulary is tiny and repetitive; perplexity on this corpus is not
  comparable to perplexity on natural text.
* The factual QA set is 10 hand-written pairs. A model can memorise it.
* No code, no multilingual text, no long-form reasoning.

## Using a real corpus

```bash
# plain text files, split on blank lines
python -m jagx.prepare --source file --input corpus/*.txt --out data/processed

# a HuggingFace dataset (streamed)
pip install datasets
python -m jagx.prepare --source hf --hf-name wikitext --hf-limit 50000 --out data/processed
```

When you supply a real corpus you are responsible for its licence and for
filtering PII, toxicity and copyrighted material. The pipeline does **not**
do that filtering for you — see `docs/WHAT_IS_NOT_DONE.md`.

## Provenance

Every prepared dataset directory contains `meta.json` recording the source,
seed, document counts, token counts and dtype, so a run can be traced back to
exactly the data that produced it.
