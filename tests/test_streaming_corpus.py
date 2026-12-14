from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from jagx.data import load_shards
from jagx.dataset_audit import audit_files
from jagx.streaming_corpus import build_streaming_corpus
from jagx.tokenizer import BPETokenizer


def _manifest(root: Path, name: str, language: str, text: str) -> Path:
    source = root / name
    source.write_text(text, encoding="utf-8")
    manifest = audit_files(
        [str(source)], language=language, source="JagX test fixture",
        license_name="CC0",
    )
    path = root / f"{name}.manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def _tokenizer(path: Path) -> None:
    BPETokenizer.train(["one two three", "four five six", "seven eight"], 300).save(path)


def test_streaming_builder_writes_small_multiple_shards_and_metadata(tmp_path: Path):
    manifest = _manifest(
        tmp_path, "yo.txt", "yo",
        "E kaaro gbogbo eniyan.\n\nBawo ni o se wa?\n\nA n ko ede Yoruba.",
    )
    tokenizer = tmp_path / "tokenizer.json"
    _tokenizer(tokenizer)
    result = build_streaming_corpus(
        [str(manifest)], str(tokenizer), str(tmp_path / "out"),
        allowed_licenses={"CC0"}, val_fraction=0.34, shard_tokens=12,
    )
    assert result["train_tokens"] > 0
    assert result["validation_tokens"] > 0
    assert len(result["shards"]) >= 2
    assert all(item["sha256"] and item["tokens"] <= 12 for item in result["shards"])
    assert result["languages"]["yo"]["train_documents"] > 0
    assert (tmp_path / "out" / "streaming_manifest.json").is_file()


def test_streaming_builder_rejects_unapproved_license(tmp_path: Path):
    manifest = _manifest(tmp_path, "ha.txt", "ha", "Sannu duniya.\n\nYaya kake?")
    tokenizer = tmp_path / "tokenizer.json"
    _tokenizer(tokenizer)
    with pytest.raises(ValueError, match="not in the explicit allowlist"):
        build_streaming_corpus(
            [str(manifest)], str(tokenizer), str(tmp_path / "out"),
            allowed_licenses={"MIT"}, val_fraction=0.5, shard_tokens=20,
        )


def test_streaming_builder_detects_source_tampering(tmp_path: Path):
    manifest = _manifest(tmp_path, "ig.txt", "ig", "Ndewo.\n\nKedu?")
    tokenizer = tmp_path / "tokenizer.json"
    _tokenizer(tokenizer)
    (tmp_path / "ig.txt").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        build_streaming_corpus(
            [str(manifest)], str(tokenizer), str(tmp_path / "out"),
            allowed_licenses={"CC0"}, val_fraction=0.5, shard_tokens=20,
        )



def test_streaming_builder_deduplicates_globally_without_in_memory_hash_set(tmp_path: Path):
    first = _manifest(
        tmp_path, "first.txt", "yo",
        "E kaaro gbogbo eniyan.\n\nBawo ni o se wa?",
    )
    second = _manifest(
        tmp_path, "second.txt", "yo",
        "E   kaaro   gbogbo eniyan.\n\nA n ko ede Yoruba.",
    )
    tokenizer = tmp_path / "tokenizer.json"
    _tokenizer(tokenizer)
    output = tmp_path / "out"
    result = build_streaming_corpus(
        [str(first), str(second)], str(tokenizer), str(output),
        allowed_licenses={"CC0"}, val_fraction=0.5, shard_tokens=20,
    )
    assert result["unique_documents"] == 3
    assert result["languages"]["yo"]["duplicate_documents"] == 1
    assert not list(output.glob(".jagx-dedup-*"))


def test_token_cap_does_not_consume_reserved_validation_split(tmp_path: Path):
    manifest = _manifest(
        tmp_path, "yo-cap.txt", "yo",
        "Long document " * 200 + "\\n\\nBawo ni o se wa?\\n\\nA n ko ede Yoruba.",
    )
    tokenizer = tmp_path / "tokenizer.json"
    _tokenizer(tokenizer)
    model_tokenizer = BPETokenizer.load(tokenizer)
    cap = (
        len(model_tokenizer.encode("Bawo ni o se wa?", add_bos=True, add_eos=True))
        + len(model_tokenizer.encode("A n ko ede Yoruba.", add_bos=True, add_eos=True))
    )
    result = build_streaming_corpus(
        [str(manifest)], str(tokenizer), str(tmp_path / "out"),
        allowed_licenses={"CC0"}, val_fraction=0.5, shard_tokens=20,
        max_tokens_per_language=cap,
    )
    stats = result["languages"]["yo"]
    assert stats["validation_documents"] == 1
    assert stats["train_documents"] == 1

def test_load_shards_reads_across_boundaries(tmp_path: Path):
    np.asarray([1, 2, 3], dtype=np.uint16).tofile(tmp_path / "train-00000.bin")
    np.asarray([4, 5, 6, 7], dtype=np.uint16).tofile(tmp_path / "train-00001.bin")
    values = load_shards(tmp_path, "train")
    assert len(values) == 7
    assert values[2:6].tolist() == [3, 4, 5, 6]
    assert values.max() == 7
