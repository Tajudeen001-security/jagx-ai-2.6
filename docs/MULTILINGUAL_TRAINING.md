# JagX multilingual corpus preparation

JagX supports a language-balanced training corpus assembled from independently
audited source manifests. The first target set includes Yoruba (`yo`), Hausa
(`ha`), Igbo (`ig`), Nigerian Pidgin (`pcm`) and English (`en`). Add other
languages when reviewed data is available.

## 1. Audit each source

Keep corpora in separate UTF-8 text files. Record the actual source and licence
or permission; do not assume that a publicly accessible page permits training.

```bash
python -m jagx.dataset_audit create --input data/raw/yoruba/*.txt --language yo --source "Source and authors" --license "Actual licence or permission" --out data/manifests/yoruba.json
python -m jagx.dataset_audit create --input data/raw/hausa/*.txt --language ha --source "Source and authors" --license "Actual licence or permission" --out data/manifests/hausa.json
python -m jagx.dataset_audit create --input data/raw/igbo/*.txt --language ig --source "Source and authors" --license "Actual licence or permission" --out data/manifests/igbo.json
```

The audit must finish with zero issues. Resolve duplicate files, encoding errors
and missing files before using a manifest.

## 2. Build a balanced multilingual dataset

```bash
make multilingual-data MANIFESTS="data/manifests/yoruba.json data/manifests/hausa.json data/manifests/igbo.json" DATA_DIR=data/processed/multilingual VOCAB_SIZE=65536
```

The builder verifies each manifest's file hashes again, rejects unresolved audit
issues and duplicate source files across manifests, then selects up to 25,000
characters per language by default. A language with no paragraph small enough to fit the budget
causes a clear error; increase the cap rather than silently excluding that language.
Change the cap with
`LANGUAGE_CHAR_BUDGET=50000`. Smaller datasets are never duplicated just to
make their counts look equal.

Paragraphs become separate training documents. A deterministic, language-
stratified split keeps each language with at least two documents represented in
both training and validation. A language with only one document remains in
training and is called out by its distribution counts.

## 3. Train and evaluate

```bash
make train CONFIG=configs/jagx-multilingual-laptop.json DATA_DIR=data/processed/multilingual
make eval
```

For the 2B architecture, prepare the tokenizer with exactly 65,536 entries as shown above.
The trainer checks the tokenizer and every token ID against the model vocabulary before
allocating the model; it refuses mismatches instead of training with unused or invalid IDs.
The 25,000-character default is only a smoke-test budget, not enough data for meaningful
2B pretraining. Increase it substantially and supply a large, audited corpus.

The output `meta.json` records training and validation document counts by
language. Keep a held-out evaluation set that is not used for tokenizer training
or model training. Ask fluent speakers to review spelling, tone marks, dialect,
code-switching, translations and factual quality. Validation loss alone does not
prove that JagX understands or speaks a language.

This is a data-pipeline milestone, not a claim of multilingual fluency. The
current small laptop configuration remains a small research experiment.