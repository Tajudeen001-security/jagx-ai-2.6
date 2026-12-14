# JagX streaming corpus factory

The 2B training profile requires a large, audited dataset. The older multilingual
builder is a small-data convenience tool and loads its selected documents in RAM;
it is not suitable for 40B-token pretraining.

## New streaming path

1. Audit source files with explicit language, source and license metadata:
   `python -m jagx.dataset_audit create --input corpus/yo.txt --language yo --source "..." --license CC0 --out manifests/yo.json`
2. Train the 65,536-token JagX BPE tokenizer on a representative, legally approved
   sample. Tokenizer training is a separate sampling step; do not train it by
   loading the full pretraining corpus into RAM.
3. Build bounded-size shards:
   `make streaming-data MANIFESTS="manifests/yo.json manifests/ha.json" TOKENIZER=data/tokenizer.json ALLOWED_LICENSES="CC0"`
4. Inspect `streaming_manifest.json`, source hashes, license allowlist, language
   distribution, deduplication counts and shard hashes before training.
5. Run the 2B profile only after the manifest proves the required training-token
   count and the machine passes CUDA/BF16/VRAM preflight.

## Guarantees and boundaries

- Source files are SHA-256 checked incrementally against the audit manifests.
- UTF-8 text is read paragraph-by-paragraph; entire source files are not loaded.
- Documents are deduplicated globally using normalized-text SHA-256, with a temporary SQLite hash index on disk instead of retaining every document hash in a Python set. This keeps deduplication memory bounded as the corpus grows; temporary index files are removed after the build.
- For each language, the first unique document is reserved for validation and the second for training; later documents use a deterministic seed/language/document-hash split, ensuring both subsets exist for languages with at least two unique documents.
- License names must be explicitly allowlisted by the operator. This is metadata
  enforcement, not a legal determination; review the actual license terms.
- Token IDs are written incrementally to bounded-size uint16 shards.
- The manifest records source provenance, language counts, token counts, shard
  sizes and SHA-256 checksums.
- Training reads shard files using read-only memory maps and samples across shard
  boundaries without concatenating the full corpus in RAM.

The factory does not fetch datasets from the internet, infer permission from a
dataset name, or silently include unknown-license data. It does not claim the
corpus is 40B tokens merely because the pipeline completed.
