from __future__ import annotations

import json
from pathlib import Path

import pytest

from jagx.data import _split_documents, prepare
from jagx.dataset_audit import audit_files
from jagx.multilingual import load_balanced_corpus


def _manifest(path: Path, language: str, content: str) -> Path:
    source = path / f"{language}.txt"
    source.write_text(content, encoding="utf-8")
    data = audit_files(
        [str(source)],
        language=language,
        source="JagX multilingual fixture",
        license_name="CC0",
    )
    output = path / f"{language}.manifest.json"
    output.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return output


def test_language_split_keeps_each_multi_document_language_in_validation():
    docs = ["yo one", "yo two", "yo three", "ha one", "ha two", "ha three"]
    labels = ["yo", "yo", "yo", "ha", "ha", "ha"]
    train, validation, train_labels, validation_labels = _split_documents(
        docs, val_fraction=0.34, seed=7, groups=labels
    )
    assert set(train_labels or []) == {"yo", "ha"}
    assert len(train) + len(validation) == len(docs)
    assert len(validation) >= 2
    assert set(validation_labels or []) == {"yo", "ha"}


def test_language_split_rejects_mismatched_labels():
    with pytest.raises(ValueError, match="one label"):
        _split_documents(["one", "two"], val_fraction=0.2, seed=1, groups=["en"])


def test_balanced_corpus_caps_each_language_without_oversampling(tmp_path: Path):
    yo = _manifest(tmp_path, "yo", "Yoruba sentence one.\n\nYoruba sentence two.")
    ha = _manifest(tmp_path, "ha", "Hausa sentence one.\n\nHausa sentence two.")
    docs, labels, report = load_balanced_corpus(
        [str(yo), str(ha)], max_chars_per_language=40, seed=4
    )
    assert set(labels) == {"yo", "ha"}
    assert len(docs) == len(labels)
    assert report["yo"]["selected_characters"] <= 40
    assert report["ha"]["selected_characters"] <= 40
    assert report["yo"]["selected_documents"] <= report["yo"]["source_documents"]


def test_balanced_corpus_rejects_changed_source(tmp_path: Path):
    manifest = _manifest(tmp_path, "ig", "Ndewo. Kedu?")
    (tmp_path / "ig.txt").write_text("changed after audit", encoding="utf-8")
    with pytest.raises(ValueError, match="sha256 does not match"):
        load_balanced_corpus([str(manifest)])


def test_prepare_writes_language_distribution(tmp_path: Path):
    docs = ["Yoruba A", "Yoruba B", "Yoruba C", "Hausa A", "Hausa B", "Hausa C"]
    labels = ["yo", "yo", "yo", "ha", "ha", "ha"]
    prepare(docs, tmp_path, vocab_size=300, seed=9, val_fraction=0.34, groups=labels)
    meta = json.loads((tmp_path / "meta.json").read_text(encoding="utf-8"))
    assert set(meta["train_documents_by_language"]) == {"yo", "ha"}
    assert set(meta["validation_documents_by_language"]) == {"yo", "ha"}
