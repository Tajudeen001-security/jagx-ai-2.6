"""Byte-level BPE tokenizer.

Pure-Python, dependency-free, and deterministic. It is deliberately simple:
the point is that the whole pipeline (train tokenizer -> tokenize -> train
model -> evaluate) runs end to end on a laptop with no downloads.

Design
------
* Base vocabulary is the 256 byte values, so *any* UTF-8 string round-trips
  exactly (no <unk> token, no information loss).
* Merges are learned greedily by most-frequent adjacent pair, the classic BPE
  algorithm, with a fixed number of merge operations.
* Special tokens are appended after the byte range and are never produced by
  merges.

This is not a production tokenizer (no regex pre-tokenisation, no
sentencepiece-style normalisation). It is correct, reproducible and fast
enough for corpora up to a few hundred MB.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>"]


class BPETokenizer:
    def __init__(self, merges: dict[tuple[int, int], int] | None = None) -> None:
        self.merges: dict[tuple[int, int], int] = merges or {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self._rebuild_vocab()

    # ------------------------------------------------------------------ vocab
    def _rebuild_vocab(self) -> None:
        self.vocab = {i: bytes([i]) for i in range(256)}
        for (a, b), idx in sorted(self.merges.items(), key=lambda kv: kv[1]):
            self.vocab[idx] = self.vocab[a] + self.vocab[b]
        base = 256 + len(self.merges)
        for i, tok in enumerate(SPECIAL_TOKENS):
            self.vocab[base + i] = tok.encode("utf-8")

    @property
    def n_special(self) -> int:
        return len(SPECIAL_TOKENS)

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges) + self.n_special

    @property
    def pad_id(self) -> int:
        return 256 + len(self.merges) + SPECIAL_TOKENS.index("<pad>")

    @property
    def bos_id(self) -> int:
        return 256 + len(self.merges) + SPECIAL_TOKENS.index("<bos>")

    @property
    def eos_id(self) -> int:
        return 256 + len(self.merges) + SPECIAL_TOKENS.index("<eos>")

    # ------------------------------------------------------------------ train
    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int = 4096,
        verbose: bool = False,
    ) -> "BPETokenizer":
        """Learn merges until ``vocab_size`` is reached (or no pairs remain)."""
        target_merges = max(0, vocab_size - 256 - len(SPECIAL_TOKENS))
        # Work on lists of ints; one list per document.
        docs: list[list[int]] = [list(t.encode("utf-8")) for t in texts if t]
        if not docs:
            raise ValueError("cannot train a tokenizer on an empty corpus")

        merges: dict[tuple[int, int], int] = {}
        for step in range(target_merges):
            counts: Counter[tuple[int, int]] = Counter()
            for d in docs:
                for pair in zip(d, d[1:]):
                    counts[pair] += 1
            if not counts:
                break
            pair, freq = counts.most_common(1)[0]
            if freq < 2:
                break
            new_id = 256 + len(merges)
            merges[pair] = new_id
            docs = [_apply_merge(d, pair, new_id) for d in docs]
            if verbose and (step + 1) % 200 == 0:
                print(f"  merge {step + 1}/{target_merges} pair={pair} freq={freq}")
        return cls(merges)

    # ----------------------------------------------------------------- encode
    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = list(text.encode("utf-8"))
        if not self.merges:
            out = ids
        else:
            # Repeatedly apply the lowest-index merge that is present.
            while True:
                best: tuple[int, int] | None = None
                best_rank = None
                for pair in zip(ids, ids[1:]):
                    rank = self.merges.get(pair)
                    if rank is not None and (best_rank is None or rank < best_rank):
                        best, best_rank = pair, rank
                if best is None:
                    break
                ids = _apply_merge(ids, best, self.merges[best])
            out = ids
        if add_bos:
            out = [self.bos_id] + out
        if add_eos:
            out = out + [self.eos_id]
        return out

    def decode(self, ids: Sequence[int]) -> str:
        special = {self.pad_id, self.bos_id, self.eos_id}
        buf = bytearray()
        for i in ids:
            if i in special:
                continue
            piece = self.vocab.get(int(i))
            if piece is None:
                continue
            buf.extend(piece)
        return buf.decode("utf-8", errors="replace")

    # ------------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        payload = {
            "version": 1,
            "special_tokens": SPECIAL_TOKENS,
            "merges": [[a, b, idx] for (a, b), idx in self.merges.items()],
        }
        Path(path).write_text(json.dumps(payload))

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        payload = json.loads(Path(path).read_text())
        merges = {(int(a), int(b)): int(i) for a, b, i in payload["merges"]}
        return cls(merges)


def _apply_merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    out: list[int] = []
    i = 0
    n = len(ids)
    a, b = pair
    while i < n:
        if i < n - 1 and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out
