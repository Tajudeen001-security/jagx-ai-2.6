"""Data pipeline: bounded-memory token shard loading and batch iteration."""
from __future__ import annotations

from pathlib import Path
from typing import Iterator, Sequence

import numpy as np


class ShardedTokenArray:
    """Read-only logical array over multiple uint16 memmapped shards."""
    def __init__(self, paths: Sequence[Path]) -> None:
        if not paths:
            raise FileNotFoundError("no token shards found")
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
        if len(chunks) == 1:
            return chunks[0]
        return np.concatenate(chunks)


def load_shard(path: str | Path) -> np.ndarray:
    """Memory-map a legacy single uint16 shard."""
    shard = Path(path)
    if not shard.exists():
        raise FileNotFoundError(f"token shard not found: {shard}")
    if shard.stat().st_size % 2:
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
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (x, y) int64 batches across one or more memory-mapped shards."""
    rng = np.random.default_rng(seed)
    count = len(data) - seq_len - 1
    if count <= 0:
        raise ValueError(f"corpus too small: {len(data)} tokens, need > {seq_len + 1}")
    while True:
        starts = rng.integers(0, count, size=batch_size)
        x = np.stack([data[int(start):int(start) + seq_len] for start in starts]).astype(np.int64)
        y = np.stack([data[int(start) + 1:int(start) + 1 + seq_len] for start in starts]).astype(np.int64)
        yield x, y
