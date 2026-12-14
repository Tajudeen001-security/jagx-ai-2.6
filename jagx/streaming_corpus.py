"""Bounded-memory, provenance-checked corpus builder for native JagX pretraining.

The tokenizer is trained separately on a representative sample. This module only
loads that tokenizer and streams audited UTF-8 source files into uint16 token shards.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import numpy as np

from .dataset_audit import validate_manifest
from .tokenizer import BPETokenizer

_ALLOWED_SUFFIXES = {".txt", ".md", ".text"}


def _sha256_file(path: Path, chunk_bytes: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def _paragraphs(path: Path, max_document_chars: int) -> Iterator[str]:
    """Yield blank-line-separated documents without reading a whole source file."""
    parts: list[str] = []
    size = 0
    with path.open("r", encoding="utf-8", errors="strict", newline=None) as handle:
        for line in handle:
            if not line.strip():
                if parts:
                    document = "".join(parts).strip()
                    if document:
                        yield document
                    parts, size = [], 0
                continue
            size += len(line)
            if size > max_document_chars:
                raise ValueError(
                    f"document in {path} exceeds max_document_chars="
                    f"{max_document_chars}; split the source into smaller paragraphs"
                )
            parts.append(line)
    if parts:
        document = "".join(parts).strip()
        if document:
            yield document


def _split_for(document_hash: str, language: str, seed: int, val_fraction: float) -> str:
    key = f"{seed}:{language}:{document_hash}".encode("utf-8")
    value = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") / 2**64
    return "val" if value < val_fraction else "train"


class _ShardWriter:
    def __init__(self, output: Path, split: str, shard_tokens: int) -> None:
        self.output, self.split, self.shard_tokens = output, split, shard_tokens
        self.index = 0
        self.written = 0
        self.handle = None
        self.paths: list[Path] = []
        self._open()

    def _open(self) -> None:
        path = self.output / f"{self.split}-{self.index:05d}.bin"
        self.handle = path.open("wb")
        self.paths.append(path)
        self.in_shard = 0

    def write(self, ids: list[int]) -> None:
        offset = 0
        if self.in_shard == self.shard_tokens:
            self.handle.close()
            self.index += 1
            self._open()
        while offset < len(ids):
            capacity = self.shard_tokens - self.in_shard
            take = min(capacity, len(ids) - offset)
            np.asarray(ids[offset:offset + take], dtype=np.uint16).tofile(self.handle)
            offset += take
            self.in_shard += take
            self.written += take
            if self.in_shard == self.shard_tokens and offset < len(ids):
                self.handle.close()
                self.index += 1
                self._open()

    def close(self) -> None:
        if self.handle and not self.handle.closed:
            self.handle.close()
        if self.written == 0:
            for path in self.paths:
                path.unlink(missing_ok=True)


class _DiskDocumentDeduplicator:
    """Disk-backed global document hash index with bounded Python memory."""
    def __init__(self, directory: Path) -> None:
        self._temporary = tempfile.TemporaryDirectory(prefix=".jagx-dedup-", dir=directory)
        database = Path(self._temporary.name) / "documents.sqlite3"
        self._connection = sqlite3.connect(database)
        self._connection.execute("PRAGMA journal_mode=OFF")
        self._connection.execute("PRAGMA synchronous=OFF")
        self._connection.execute("PRAGMA temp_store=FILE")
        self._connection.execute("PRAGMA cache_size=-8192")
        self._connection.execute("CREATE TABLE seen (digest TEXT PRIMARY KEY) WITHOUT ROWID")
        self.count = 0

    def add(self, digest: str) -> bool:
        cursor = self._connection.execute(
            "INSERT OR IGNORE INTO seen (digest) VALUES (?)", (digest,)
        )
        if cursor.rowcount == 1:
            self.count += 1
            return True
        return False

    def close(self) -> None:
        try:
            self._connection.close()
        finally:
            self._temporary.cleanup()


def build_streaming_corpus(
    manifest_paths: list[str],
    tokenizer_path: str,
    out_dir: str,
    *,
    allowed_licenses: set[str],
    val_fraction: float = 0.05,
    seed: int = 1337,
    shard_tokens: int = 50_000_000,
    max_document_chars: int = 1_000_000,
    max_tokens_per_language: int | None = None,
) -> dict:
    """Stream audited documents to bounded-size train/validation shards.

    Duplicate documents are removed globally by normalized-text SHA-256. Split
    assignment is stable per (seed, language, document hash), preventing a source
    file from being loaded into memory and keeping language representation.
    """
    if not manifest_paths:
        raise ValueError("at least one audited manifest is required")
    if not allowed_licenses or any(not item.strip() for item in allowed_licenses):
        raise ValueError("an explicit non-empty allowed license list is required")
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1")
    if shard_tokens < 1 or max_document_chars < 1:
        raise ValueError("shard_tokens and max_document_chars must be positive")
    if max_tokens_per_language is not None and max_tokens_per_language < 1:
        raise ValueError("max_tokens_per_language must be positive")

    tokenizer = BPETokenizer.load(tokenizer_path)
    if tokenizer.vocab_size > 65536:
        raise ValueError("uint16 shards support tokenizer vocabularies up to 65536")
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    tokenizer_destination = output / "tokenizer.json"
    if Path(tokenizer_path).resolve() != tokenizer_destination.resolve():
        shutil.copy2(tokenizer_path, tokenizer_destination)
    # Never mix a new corpus with stale shards from an earlier build.
    for old in output.glob("train-*.bin"):
        old.unlink()
    for old in output.glob("val-*.bin"):
        old.unlink()

    writers = {
        "train": _ShardWriter(output, "train", shard_tokens),
        "val": _ShardWriter(output, "val", shard_tokens),
    }
    seen_documents = _DiskDocumentDeduplicator(output)
    language_unique_counts: dict[str, int] = defaultdict(int)
    language_stats: dict[str, dict[str, int]] = defaultdict(
        lambda: {"source_documents": 0, "duplicate_documents": 0,
                 "train_documents": 0, "validation_documents": 0,
                 "train_tokens": 0, "validation_tokens": 0}
    )
    source_records: list[dict] = []
    try:
        for manifest_path in manifest_paths:
            manifest_file = Path(manifest_path)
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            errors = validate_manifest(manifest, check_files=False)
            if errors:
                raise ValueError(f"invalid manifest {manifest_file}: " + "; ".join(errors))
            if manifest.get("issues"):
                raise ValueError(f"manifest {manifest_file} contains unresolved audit issues")
            for item in manifest["files"]:
                language = str(item.get("language", "")).strip()
                source = str(item.get("source", "")).strip()
                license_name = str(item.get("license", "")).strip()
                if not language or not source:
                    raise ValueError(f"missing language/source provenance in {manifest_file}")
                if license_name not in allowed_licenses:
                    raise ValueError(
                        f"license {license_name!r} for {item.get('path')} is not in "
                        "the explicit allowlist; review rights before including it"
                    )
                path = Path(item["path"])
                if path.suffix.lower() not in _ALLOWED_SUFFIXES or not path.is_file():
                    raise ValueError(f"unsupported or missing source file: {path}")
                actual_hash = _sha256_file(path)
                if actual_hash != item["sha256"]:
                    raise ValueError(f"source SHA-256 mismatch: {path}")
                file_record = {
                    "path": str(path), "language": language, "source": source,
                    "license": license_name, "sha256": actual_hash,
                    "documents_seen": 0, "documents_kept": 0,
                }
                for document in _paragraphs(path, max_document_chars):
                    stats = language_stats[language]
                    stats["source_documents"] += 1
                    file_record["documents_seen"] += 1
                    normalized = " ".join(document.split())
                    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
                    if not seen_documents.add(digest):
                        stats["duplicate_documents"] += 1
                        continue
                    ids = tokenizer.encode(document, add_bos=True, add_eos=True)
                    # Apply the token cap before assigning the reserved first
                    # validation and second training examples. Otherwise a document
                    # skipped by the cap could consume a reserved split slot.
                    if max_tokens_per_language is not None:
                        used = stats["train_tokens"] + stats["validation_tokens"]
                        if used + len(ids) > max_tokens_per_language:
                            continue
                    # Guarantee a train and validation example for every language
                    # with at least two accepted unique documents, without buffering.
                    language_unique_counts[language] += 1
                    if language_unique_counts[language] == 1:
                        split = "val"
                    elif language_unique_counts[language] == 2:
                        split = "train"
                    else:
                        split = _split_for(digest, language, seed, val_fraction)
                    writers[split].write(ids)
                    stats_split = "validation" if split == "val" else split
                    stats[f"{stats_split}_documents"] += 1
                    stats[f"{stats_split}_tokens"] += len(ids)
                    file_record["documents_kept"] += 1
                source_records.append(file_record)
    finally:
        for writer in writers.values():
            writer.close()
        seen_documents.close()

    train_tokens = writers["train"].written
    val_tokens = writers["val"].written
    if train_tokens == 0 or val_tokens == 0:
        raise ValueError(
            f"streaming split produced train={train_tokens} and validation={val_tokens} "
            "tokens; add more documents or adjust val_fraction"
        )

    shard_records = []
    for split, writer in writers.items():
        for path in writer.paths:
            if path.exists():
                shard_records.append({
                    "path": path.name, "split": split,
                    "tokens": path.stat().st_size // np.dtype(np.uint16).itemsize,
                    "bytes": path.stat().st_size, "sha256": _sha256_file(path),
                })
    metadata = {
        "schema_version": 1,
        "builder": "JagX streaming corpus factory",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "tokenizer": "tokenizer.json",
        "tokenizer_source": str(Path(tokenizer_path)),
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "dtype": "uint16",
        "seed": seed,
        "validation_fraction": val_fraction,
        "allowed_licenses": sorted(allowed_licenses),
        "deduplication": "global normalized-document SHA-256",
        "train_tokens": train_tokens,
        "validation_tokens": val_tokens,
        "unique_documents": seen_documents.count,
        "languages": dict(sorted(language_stats.items())),
        "sources": source_records,
        "shards": shard_records,
    }
    (output / "streaming_manifest.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream audited JagX corpora into token shards")
    parser.add_argument("--manifest", nargs="+", required=True)
    parser.add_argument("--tokenizer", required=True, help="pretrained JagX tokenizer JSON")
    parser.add_argument("--out", default="data/processed/jagx-streaming")
    parser.add_argument("--allow-license", nargs="+", required=True,
                        help="explicit license names approved for this training run")
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--shard-tokens", type=int, default=50_000_000)
    parser.add_argument("--max-document-chars", type=int, default=1_000_000)
    parser.add_argument("--max-tokens-per-language", type=int, default=None)
    args = parser.parse_args()
    result = build_streaming_corpus(
        args.manifest, args.tokenizer, args.out,
        allowed_licenses=set(args.allow_license), val_fraction=args.val_fraction,
        seed=args.seed, shard_tokens=args.shard_tokens,
        max_document_chars=args.max_document_chars,
        max_tokens_per_language=args.max_tokens_per_language,
    )
    print(json.dumps({
        "output": args.out, "train_tokens": result["train_tokens"],
        "validation_tokens": result["validation_tokens"],
        "unique_documents": result["unique_documents"],
        "shards": len(result["shards"]), "languages": result["languages"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
