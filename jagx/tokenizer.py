"""Deterministic byte-level BPE tokenizer with heap-based training and encoding."""
from __future__ import annotations

import heapq
import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Sequence

SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>"]


class BPETokenizer:
    def __init__(self, merges: dict[tuple[int, int], int] | None = None) -> None:
        self.merges: dict[tuple[int, int], int] = merges or {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self._rebuild_vocab()

    def _rebuild_vocab(self) -> None:
        self.vocab = {i: bytes([i]) for i in range(256)}
        for (left, right), token_id in sorted(self.merges.items(), key=lambda item: item[1]):
            self.vocab[token_id] = self.vocab[left] + self.vocab[right]
        base = 256 + len(self.merges)
        for index, token in enumerate(SPECIAL_TOKENS):
            self.vocab[base + index] = token.encode("utf-8")

    @property
    def n_special(self) -> int:
        return len(SPECIAL_TOKENS)

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges) + self.n_special

    @property
    def pad_id(self) -> int:
        return 256 + len(self.merges)

    @property
    def bos_id(self) -> int:
        return 257 + len(self.merges)

    @property
    def eos_id(self) -> int:
        return 258 + len(self.merges)

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int = 4096,
        verbose: bool = False,
    ) -> "BPETokenizer":
        """Learn BPE merges with local pair-count updates instead of rescanning all text."""
        if vocab_size < 259 or vocab_size > 65536:
            raise ValueError("vocab_size must be between 259 and 65536")
        documents = [list(text.encode("utf-8")) for text in texts if text]
        if not documents:
            raise ValueError("cannot train a tokenizer on an empty corpus")

        values = [list(document) for document in documents]
        previous = [list(range(-1, len(document) - 1)) for document in documents]
        following = [list(range(1, len(document) + 1)) for document in documents]
        active = [[True] * len(document) for document in documents]
        for links in following:
            if links:
                links[-1] = -1

        positions: dict[tuple[int, int], set[tuple[int, int]]] = defaultdict(set)
        position_heaps: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
        counts: dict[tuple[int, int], int] = defaultdict(int)
        versions: dict[tuple[int, int], int] = defaultdict(int)
        heap: list[tuple[int, int, int, int, int, int]] = []

        def publish(pair: tuple[int, int]) -> None:
            versions[pair] += 1
            count = counts.get(pair, 0)
            if count > 0:
                first_heap = position_heaps[pair]
                while first_heap and first_heap[0] not in positions[pair]:
                    heapq.heappop(first_heap)
                if not first_heap:
                    return
                first_doc, first_index = first_heap[0]
                heapq.heappush(
                    heap,
                    (-count, first_doc, first_index, pair[0], pair[1], versions[pair]),
                )

        for doc_id, document in enumerate(values):
            for index in range(len(document) - 1):
                pair = (document[index], document[index + 1])
                location = (doc_id, index)
                positions[pair].add(location)
                position_heaps[pair].append(location)
                counts[pair] += 1
        for pair in list(counts):
            heapq.heapify(position_heaps[pair])
            publish(pair)

        def remove_pair(pair: tuple[int, int], doc_id: int, index: int) -> None:
            location = (doc_id, index)
            if location not in positions[pair]:
                return
            positions[pair].remove(location)
            counts[pair] -= 1
            publish(pair)

        def add_pair(pair: tuple[int, int], doc_id: int, index: int) -> None:
            location = (doc_id, index)
            if location in positions[pair]:
                return
            positions[pair].add(location)
            heapq.heappush(position_heaps[pair], location)
            counts[pair] += 1
            publish(pair)

        merges: dict[tuple[int, int], int] = {}
        target_merges = vocab_size - 256 - len(SPECIAL_TOKENS)
        for step in range(target_merges):
            selected = None
            while heap:
                negative_count, first_doc, first_index, left, right, version = heapq.heappop(heap)
                pair = (left, right)
                if (
                    version == versions[pair]
                    and counts.get(pair, 0) == -negative_count
                    and positions[pair]
                    and position_heaps[pair]
                    and position_heaps[pair][0] == (first_doc, first_index)
                ):
                    selected = pair
                    break
            if selected is None or counts.get(selected, 0) < 2:
                break

            new_id = 256 + len(merges)
            occurrences = sorted(positions[selected])
            for doc_id, left_index in occurrences:
                right_index = following[doc_id][left_index]
                if right_index == -1:
                    remove_pair(selected, doc_id, left_index)
                    continue
                if not active[doc_id][left_index] or not active[doc_id][right_index]:
                    remove_pair(selected, doc_id, left_index)
                    continue
                if (values[doc_id][left_index], values[doc_id][right_index]) != selected:
                    remove_pair(selected, doc_id, left_index)
                    continue

                left_neighbor = previous[doc_id][left_index]
                right_neighbor = following[doc_id][right_index]
                if left_neighbor != -1:
                    remove_pair(
                        (values[doc_id][left_neighbor], values[doc_id][left_index]),
                        doc_id, left_neighbor,
                    )
                remove_pair(selected, doc_id, left_index)
                if right_neighbor != -1:
                    remove_pair(
                        (values[doc_id][right_index], values[doc_id][right_neighbor]),
                        doc_id, right_index,
                    )

                values[doc_id][left_index] = new_id
                following[doc_id][left_index] = right_neighbor
                if right_neighbor != -1:
                    previous[doc_id][right_neighbor] = left_index
                active[doc_id][right_index] = False
                previous[doc_id][right_index] = -1
                following[doc_id][right_index] = -1

                if left_neighbor != -1:
                    add_pair(
                        (values[doc_id][left_neighbor], new_id),
                        doc_id, left_neighbor,
                    )
                if right_neighbor != -1:
                    add_pair(
                        (new_id, values[doc_id][right_neighbor]),
                        doc_id, left_index,
                    )

            merges[selected] = new_id
            if verbose and (step + 1) % 200 == 0:
                print(f"  BPE merge {step + 1}/{target_merges}: {selected}")

        return cls(merges)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        values = list(text.encode("utf-8"))
        if values and self.merges:
            size = len(values)
            previous = list(range(-1, size - 1))
            following = list(range(1, size + 1))
            following[-1] = -1
            active = [True] * size
            heap: list[tuple[int, int, int]] = []

            def enqueue(index: int) -> None:
                right = following[index]
                if right == -1 or not active[index] or not active[right]:
                    return
                rank = self.merges.get((values[index], values[right]))
                if rank is not None:
                    heapq.heappush(heap, (rank, index, right))

            for index in range(size - 1):
                enqueue(index)

            while heap:
                rank, left, right = heapq.heappop(heap)
                if not active[left] or not active[right] or following[left] != right:
                    continue
                if self.merges.get((values[left], values[right])) != rank:
                    continue
                next_index = following[right]
                values[left] = rank
                following[left] = next_index
                if next_index != -1:
                    previous[next_index] = left
                active[right] = False
                previous[right] = -1
                following[right] = -1
                left_neighbor = previous[left]
                if left_neighbor != -1:
                    enqueue(left_neighbor)
                enqueue(left)

            head = 0
            while previous[head] != -1:
                head = previous[head]
            output = []
            cursor = head
            while cursor != -1:
                if active[cursor]:
                    output.append(values[cursor])
                cursor = following[cursor]
        else:
            output = values

        if add_bos:
            output = [self.bos_id] + output
        if add_eos:
            output = output + [self.eos_id]
        return output

    def decode(self, ids: Sequence[int]) -> str:
        special = {self.pad_id, self.bos_id, self.eos_id}
        buffer = bytearray()
        for token_id in ids:
            if token_id in special:
                continue
            piece = self.vocab.get(int(token_id))
            if piece is not None:
                buffer.extend(piece)
        return buffer.decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        payload = {
            "version": 2,
            "special_tokens": SPECIAL_TOKENS,
            "merges": [[left, right, token_id] for (left, right), token_id in self.merges.items()],
        }
        Path(path).write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        merges = {(int(left), int(right)): int(token_id)
                  for left, right, token_id in payload["merges"]}
        return cls(merges)
