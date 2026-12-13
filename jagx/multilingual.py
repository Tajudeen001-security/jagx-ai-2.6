"""Balanced, provenance-checked multilingual corpus assembly for JagX."""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from .data import prepare
from .dataset_audit import validate_manifest


def load_balanced_corpus(
    manifest_paths: list[str],
    *,
    max_chars_per_language: int = 250_000,
    seed: int = 1337,
) -> tuple[list[str], list[str], dict[str, dict[str, int]]]:
    """Load audited text and cap each language to a deterministic character budget.

    This downsamples larger languages; it deliberately does not duplicate smaller
    corpora to manufacture balance. Each input manifest must have valid hashes and
    no unresolved audit issues.
    """
    if max_chars_per_language < 1:
        raise ValueError("max_chars_per_language must be positive")
    by_language: dict[str, list[str]] = defaultdict(list)
    seen_hashes: set[str] = set()
    for manifest_path in manifest_paths:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        errors = validate_manifest(manifest, check_files=True)
        if errors:
            raise ValueError(f"invalid manifest {manifest_path}: " + "; ".join(errors))
        if manifest.get("issues"):
            raise ValueError(f"manifest {manifest_path} contains unresolved audit issues")
        for item in manifest["files"]:
            language = str(item["language"]).strip()
            if not language:
                raise ValueError(f"missing language label in {manifest_path}")
            digest = str(item["sha256"])
            if digest in seen_hashes:
                raise ValueError(f"duplicate source content across manifests: {item['path']}")
            seen_hashes.add(digest)
            source_text = Path(item["path"]).read_text(encoding="utf-8")
            by_language[language].extend(
                part.strip() for part in source_text.split("\n\n") if part.strip()
            )

    rng = random.Random(seed)
    docs: list[str] = []
    labels: list[str] = []
    report: dict[str, dict[str, int]] = {}
    for language in sorted(by_language):
        candidates = list(by_language[language])
        rng.shuffle(candidates)
        kept: list[str] = []
        used_chars = 0
        for document in candidates:
            size = len(document)
            if used_chars + size > max_chars_per_language:
                continue
            kept.append(document)
            used_chars += size
        if not kept and candidates:
            raise ValueError(
                f"no document for language {language!r} fits the "
                f"{max_chars_per_language}-character budget; increase the budget"
            )
        docs.extend(kept)
        labels.extend([language] * len(kept))
        report[language] = {
            "source_documents": len(candidates),
            "selected_documents": len(kept),
            "selected_characters": used_chars,
        }
    if not docs:
        raise ValueError("no usable documents found in the supplied manifests")
    order = list(range(len(docs)))
    rng.shuffle(order)
    docs = [docs[index] for index in order]
    labels = [labels[index] for index in order]
    return docs, labels, report


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare a balanced JagX multilingual corpus")
    parser.add_argument("--manifest", nargs="+", required=True, help="audited JSON manifests")
    parser.add_argument("--out", default="data/processed/multilingual")
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--max-chars-per-language", type=int, default=250_000)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    docs, labels, report = load_balanced_corpus(
        args.manifest,
        max_chars_per_language=args.max_chars_per_language,
        seed=args.seed,
    )
    result = prepare(
        docs,
        args.out,
        vocab_size=args.vocab_size,
        val_fraction=args.val_fraction,
        seed=args.seed,
        groups=labels,
    )
    summary = {
        "output": str(result.out_dir),
        "vocab_size": result.vocab_size,
        "train_tokens": result.train_tokens,
        "validation_tokens": result.val_tokens,
        "languages": report,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
