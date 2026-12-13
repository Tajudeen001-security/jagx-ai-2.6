# African and world-knowledge datasets

This repository does not contain a populated African-language corpus. Supply text
you are authorised to use; public visibility does not automatically grant training
rights. Prefer public-domain or appropriately licensed material and community
contributions with informed permission. Record the source, author/collection,
licence or permission, language, dialect/region where relevant, and restrictions.
Remove personal data unless you have a lawful basis and permission.

Suggested layout:

```text
data/raw/yoruba/
data/raw/hausa/
data/raw/igbo/
data/raw/nigerian-pidgin/
data/raw/other-african-languages/
data/raw/world-knowledge/
```

Use UTF-8 .txt, .md, or .text files. Language codes are curator declarations, not
automatic detection: ask fluent speakers to review dialect, spelling, tone marks,
code-switching, translations, factual accuracy, and cultural context.

## Audit

```bash
python -m jagx.dataset_audit create --input data/raw/yoruba/*.txt --language yo --source "Describe source and authors" --license "Actual licence or permission" --out data/manifests/yoruba.json
python -m jagx.dataset_audit validate --manifest data/manifests/yoruba.json
```

The offline auditor checks UTF-8, empty files, duplicate file content, control
characters, and SHA-256 hashes. It writes a provenance manifest. Resolve all
issues and review the metadata; a manifest is not legal advice or proof that a
licence permits model training.

## Prepare and train

```bash
python -m jagx.prepare --source file --input data/raw/yoruba/*.txt --out data/processed/yoruba --vocab-size 4096
make multilingual-data MANIFESTS="data/manifests/yoruba.json" DATA_DIR=data/processed/yoruba VOCAB_SIZE=65536
make train-2b DATA_DIR=data/processed/yoruba
python -m jagx.local --doctor
python -m jagx.local --chat
```

For multilingual training, intentionally combine balanced reviewed corpora; a
single-language run creates a language-specialised checkpoint. Keep validation
data held out and remove near-duplicates across train/validation. Evaluate with
fluent speakers and held-out tasks: loss alone does not establish language
fluency, factuality, or cultural competence.

The 12M preset is a small research experiment, not a ChatGPT-equivalent model.
Small datasets can cause memorisation. Quality depends on corpus scale, lawful
provenance, compute, and careful evaluation.
