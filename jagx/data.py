"""Data pipeline: corpus sources, cleaning, sharding and packing.

Three corpus sources are supported:

``synthetic``
    Deterministic, generated locally. Arithmetic, instruction/answer pairs and
    a small grammar. No network needed. This is what the shipped baseline is
    trained on, so the whole pipeline is reproducible offline.

``file``
    One or more plain-text files (``--input a.txt b.txt``). Use this for a real
    corpus you supply.

``hf``
    A HuggingFace dataset name, streamed. Requires ``requirements-hf.txt`` and
    network access. Not used by default.

The output of ``prepare`` is a directory containing ``train.bin`` and
``val.bin`` (uint16 token ids) plus ``meta.json`` describing exactly how they
were produced.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from .tokenizer import BPETokenizer


# --------------------------------------------------------------------- sources
def synthetic_corpus(n_examples: int = 20000, seed: int = 1337) -> list[str]:
    """Deterministic mixed corpus: arithmetic, QA, and simple prose.

    Kept intentionally small in vocabulary so a 3M-parameter model can
    actually learn it. It is a *smoke-test corpus*, not a knowledge corpus.
    """
    rng = random.Random(seed)
    docs: list[str] = []

    # 1. Arithmetic with worked answers.
    for _ in range(n_examples // 2):
        a = rng.randint(0, 99)
        b = rng.randint(0, 99)
        op = rng.choice(["+", "-", "*"])
        if op == "+":
            r = a + b
        elif op == "-":
            r = a - b
        else:
            r = a * b
        docs.append(f"Question: What is {a} {op} {b}?\nAnswer: {r}\n")

    # 2. Instruction / answer pairs about the project itself.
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
        q, a = rng.choice(facts)
        docs.append(f"Question: {q}\nAnswer: {a}\n")

    # 3. Simple prose so the model sees natural token statistics.
    subjects = ["The engineer", "The model", "The robot", "The builder", "The student"]
    verbs = ["designs", "tests", "builds", "measures", "improves"]
    objects = ["a circuit", "a dataset", "a prototype", "a benchmark", "a pipeline"]
    tails = ["carefully.", "in the lab.", "every morning.", "with the team.", "before lunch."]
    for _ in range(n_examples // 4):
        docs.append(
            f"{rng.choice(subjects)} {rng.choice(verbs)} {rng.choice(objects)} "
            f"{rng.choice(tails)}\n"
        )
    rng.shuffle(docs)
    return docs


def file_corpus(paths: Iterable[str]) -> list[str]:
    docs: list[str] = []
    for p in paths:
        text = Path(p).read_text(encoding="utf-8", errors="replace")
        # Split on blank lines into documents.
        docs.extend(chunk.strip() for chunk in text.split("\n\n") if chunk.strip())
    return docs


def hf_corpus(name: str, split: str = "train", limit: int = 50000) -> list[str]:
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:  # pragma: no cover - optional path
        raise SystemExit(
            "The 'hf' source needs the `datasets` package. "
            "Install it with: pip install datasets"
        ) from exc
    ds = load_dataset(name, split=split, streaming=True)
    docs: list[str] = []
    for i, row in enumerate(ds):
        if i >= limit:
            break
        text = row.get("text") or row.get("content") or ""
        if text:
            docs.append(text)
    return docs


# ------------------------------------------------------------------- pipeline
@dataclass
class PreparedData:
    out_dir: Path
    vocab_size: int
    train_tokens: int
    val_tokens: int


def prepare(
    docs: list[str],
    out_dir: str | Path,
    vocab_size: int = 4096,
    val_fraction: float = 0.05,
    seed: int = 1337,
    tokenizer: BPETokenizer | None = None,
) -> PreparedData:
    """Train (or reuse) a tokenizer, tokenize, split, and write uint16 shards."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    docs = list(docs)
    rng.shuffle(docs)
    n_val = max(1, int(len(docs) * val_fraction))
    val_docs, train_docs = docs[:n_val], docs[n_val:]

    if tokenizer is None:
        tokenizer = BPETokenizer.train(train_docs, vocab_size=vocab_size)
    tokenizer.save(out / "tokenizer.json")

    def encode_all(ds: list[str]) -> np.ndarray:
        ids: list[int] = []
        for d in ds:
            ids.extend(tokenizer.encode(d, add_bos=True, add_eos=True))
        return np.asarray(ids, dtype=np.uint16)

    train_ids = encode_all(train_docs)
    val_ids = encode_all(val_docs)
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
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return PreparedData(out, tokenizer.vocab_size, int(train_ids.size), int(val_ids.size))


def load_shard(path: str | Path) -> np.ndarray:
    return np.fromfile(path, dtype=np.uint16)


def batch_iterator(
    data: np.ndarray,
    batch_size: int,
    seq_len: int,
    seed: int = 0,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (x, y) int64 batches where y is x shifted by one token."""
    rng = np.random.default_rng(seed)
    n = len(data) - seq_len - 1
    if n <= 0:
        raise ValueError(
            f"corpus too small: {len(data)} tokens, need > {seq_len + 1}"
        )
    while True:
        starts = rng.integers(0, n, size=batch_size)
        x = np.stack([data[s : s + seq_len] for s in starts]).astype(np.int64)
        y = np.stack([data[s + 1 : s + 1 + seq_len] for s in starts]).astype(np.int64)
        yield x, y
