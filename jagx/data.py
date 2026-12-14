"""Data pipeline: corpus sources, cleaning, sharding and packing.

Supports deterministic synthetic data, local text files and optional streamed
Hugging Face datasets. The multilingual path supplies language labels so the
train/validation split can be stratified without changing the binary format.
"""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np

from .tokenizer import BPETokenizer


def synthetic_corpus(n_examples: int = 20000, seed: int = 1337) -> list[str]:
    """Deterministic smoke-test corpus; not a knowledge corpus."""
    rng = random.Random(seed)
    docs: list[str] = []
    for _ in range(n_examples // 2):
        a, b = rng.randint(0, 99), rng.randint(0, 99)
        op = rng.choice(["+", "-", "*"])
        result = a + b if op == "+" else a - b if op == "-" else a * b
        docs.append(f"Question: What is {a} {op} {b}?\nAnswer: {result}\n")
    facts = [
        ("What is JagX AI 2.6?", "JagX AI 2.6 is a language model stack built by JagX and JRILICENSE."),
        ("Who builds JagX AI?", "JagX AI is built by JagX and JRILICENSE."),
        ("What language is JagX AI written in?", "The JagX AI stack is written in Python."),
        ("What is the capital of Nigeria?", "The capital of Nigeria is Abuja."),
        ("What is the capital of France?", "The capital of France is Paris."),
        ("What is the largest planet?", "The largest planet is Jupiter."),
        ("What is water made of?", "Water is made of hydrogen and oxygen."),
        ("How many days are in a week?", "There are seven days in a week."),
        ("What is the speed of light?", "The speed of light is about 299792 kilometres per second."),
        ("What does CPU stand for?", "CPU stands for central processing unit."),
    ]
    for _ in range(n_examples // 4):
        q, answer = rng.choice(facts)
        docs.append(f"Question: {q}\nAnswer: {answer}\n")
    subjects = ["The engineer", "The model", "The robot", "The builder", "The student"]
    verbs = ["designs", "tests", "builds", "measures", "improves"]
    objects = ["a circuit", "a dataset", "a prototype", "a benchmark", "a pipeline"]
    tails = ["carefully.", "in the lab.", "every morning.", "with the team.", "before lunch."]
    for _ in range(n_examples // 4):
        docs.append(f"{rng.choice(subjects)} {rng.choice(verbs)} {rng.choice(objects)} {rng.choice(tails)}\n")
    rng.shuffle(docs)
    return docs


def file_corpus(paths: Iterable[str]) -> list[str]:
    docs: list[str] = []
    for raw_path in paths:
        text = Path(raw_path).read_text(encoding="utf-8", errors="replace")
        docs.extend(chunk.strip() for chunk in text.split("\n\n") if chunk.strip())
    return docs


def hf_corpus(name: str, split: str = "train", limit: int = 50000) -> list[str]:
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("The 'hf' source needs datasets; install the optional datasets package") from exc
    dataset = load_dataset(name, split=split, streaming=True)
    docs: list[str] = []
    for index, row in enumerate(dataset):
        if index >= limit:
            break
        value = row.get("text") or row.get("content") or ""
        if value:
            docs.append(value)
    return docs


@dataclass
class PreparedData:
    out_dir: Path
    vocab_size: int
    train_tokens: int
    val_tokens: int


def _split_documents(
    docs: list[str], *, val_fraction: float, seed: int,
    groups: list[str] | None = None,
) -> tuple[list[str], list[str], list[str] | None, list[str] | None]:
    """Split deterministically; when labels exist, preserve each language in validation."""
    if not docs:
        raise ValueError("cannot prepare an empty corpus")
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1")
    rng = random.Random(seed)
    if groups is None:
        indices = list(range(len(docs)))
        rng.shuffle(indices)
        n_val = max(1, int(len(indices) * val_fraction))
        val_indices, train_indices = indices[:n_val], indices[n_val:]
        return ([docs[i] for i in train_indices], [docs[i] for i in val_indices], None, None)
    if len(groups) != len(docs):
        raise ValueError("groups must contain exactly one label per document")
    buckets: dict[str, list[int]] = defaultdict(list)
    for index, label in enumerate(groups):
        if not str(label).strip():
            raise ValueError("group labels must be non-empty")
        buckets[str(label)].append(index)
    train_indices: list[int] = []
    val_indices: list[int] = []
    for label in sorted(buckets):
        indices = buckets[label]
        rng.shuffle(indices)
        n_val = min(len(indices) - 1, max(1, int(len(indices) * val_fraction))) if len(indices) > 1 else 0
        val_indices.extend(indices[:n_val])
        train_indices.extend(indices[n_val:])
    if not val_indices:
        raise ValueError("stratified split needs at least one group with two or more documents")
    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    return (
        [docs[i] for i in train_indices],
        [docs[i] for i in val_indices],
        [str(groups[i]) for i in train_indices],
        [str(groups[i]) for i in val_indices],
    )


def prepare(
    docs: list[str],
    out_dir: str | Path,
    vocab_size: int = 4096,
    val_fraction: float = 0.05,
    seed: int = 1337,
    tokenizer: BPETokenizer | None = None,
    groups: list[str] | None = None,
) -> PreparedData:
    """Train/reuse a tokenizer, stratify if labels are supplied, and write uint16 shards."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_docs, val_docs, train_groups, val_groups = _split_documents(
        list(docs), val_fraction=val_fraction, seed=seed, groups=groups
    )
    if tokenizer is None:
        tokenizer = BPETokenizer.train(train_docs, vocab_size=vocab_size)
    tokenizer.save(out / "tokenizer.json")

    def encode_all(items: list[str]) -> np.ndarray:
        token_ids: list[int] = []
        for document in items:
            token_ids.extend(tokenizer.encode(document, add_bos=True, add_eos=True))
        return np.asarray(token_ids, dtype=np.uint16)

    train_ids, val_ids = encode_all(train_docs), encode_all(val_docs)
    train_ids.tofile(out / "train.bin")
    val_ids.tofile(out / "val.bin")
    meta = {
        "vocab_size": tokenizer.vocab_size,
        "train_tokens": int(train_ids.size),
        "val_tokens": int(val_ids.size),
        "train_docs": len(train_docs),
        "val_docs": len(val_docs),
        "val_fraction": val_fraction,
        "seed": seed,
        "dtype": "uint16",
    }
    if groups is not None:
        meta["train_documents_by_language"] = dict(sorted(Counter(train_groups or []).items()))
        meta["validation_documents_by_language"] = dict(sorted(Counter(val_groups or []).items()))
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return PreparedData(out, tokenizer.vocab_size, int(train_ids.size), int(val_ids.size))


class ShardedTokenArray:
    """Read-only logical array over multiple uint16 memory-mapped shards."""
    def __init__(self, paths: Sequence[Path]) -> None:
        self.shards = []
        self.ends = []
        total = 0
        for path in paths:
            if path.stat().st_size % 2:
                raise ValueError(f"token shard has an invalid byte length: {path}")
            if path.stat().st_size == 0:
                continue
            shard = np.memmap(path, dtype=np.uint16, mode="r")
            self.shards.append(shard)
            total += len(shard)
            self.ends.append(total)
        self.size = total
        if not self.shards:
            raise ValueError("token shards are empty")

    def __len__(self) -> int:
        return self.size

    def max(self) -> int:
        return max(int(shard.max()) for shard in self.shards)

    def __getitem__(self, key):
        if isinstance(key, int):
            index = key if key >= 0 else self.size + key
            if not 0 <= index < self.size:
                raise IndexError(index)
            shard_index = int(np.searchsorted(self.ends, index, side="right"))
            start = 0 if shard_index == 0 else self.ends[shard_index - 1]
            return self.shards[shard_index][index - start]
        if not isinstance(key, slice) or key.step not in (None, 1):
            raise TypeError("sharded token arrays support integer and contiguous slice access")
        start, stop, _ = key.indices(self.size)
        if stop <= start:
            return np.empty(0, dtype=np.uint16)
        chunks = []
        cursor = start
        while cursor < stop:
            shard_index = int(np.searchsorted(self.ends, cursor, side="right"))
            shard_start = 0 if shard_index == 0 else self.ends[shard_index - 1]
            local_start = cursor - shard_start
            take = min(stop - cursor, len(self.shards[shard_index]) - local_start)
            chunks.append(self.shards[shard_index][local_start:local_start + take])
            cursor += take
        return chunks[0] if len(chunks) == 1 else np.concatenate(chunks)


def load_shard(path: str | Path) -> np.ndarray:
    """Memory-map uint16 token shards so large corpora do not load fully into RAM."""
    shard = Path(path)
    if not shard.exists():
        raise FileNotFoundError(f"token shard not found: {shard}")
    if shard.stat().st_size % np.dtype(np.uint16).itemsize:
        raise ValueError(f"token shard has an invalid byte length: {shard}")
    if shard.stat().st_size == 0:
        return np.empty(0, dtype=np.uint16)
    return np.memmap(shard, dtype=np.uint16, mode="r")


def load_shards(directory: str | Path, split: str) -> ShardedTokenArray | np.ndarray:
    """Load numbered streaming shards, falling back to the legacy split.bin file."""
    root = Path(directory)
    numbered = sorted(root.glob(f"{split}-[0-9][0-9][0-9][0-9][0-9].bin"))
    if numbered:
        return ShardedTokenArray(numbered)
    return load_shard(root / f"{split}.bin")


def batch_iterator(
    data: np.ndarray, batch_size: int, seq_len: int, seed: int = 0,
    rng: np.random.Generator | None = None,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (x, y) batches; an explicit Generator makes sampler state resumable."""
    rng = rng if rng is not None else np.random.default_rng(seed)
    count = len(data) - seq_len - 1
    if count <= 0:
        raise ValueError(f"corpus too small: {len(data)} tokens, need > {seq_len + 1}")
    while True:
        starts = rng.integers(0, count, size=batch_size)
        x = np.stack([data[int(start):int(start) + seq_len] for start in starts]).astype(np.int64)
        y = np.stack([data[int(start) + 1:int(start) + 1 + seq_len] for start in starts]).astype(np.int64)
        yield x, y
