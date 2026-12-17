import json
from itertools import pairwise
from pathlib import Path

import torch
from rich.progress import track
from torch import Tensor

BASE_VOCAB_SIZE = 256


def get_stats(ids):
    counts = {}

    for pair in pairwise(ids):
        counts[pair] = counts.get(pair, 0) + 1

    return counts


def merge(ids, pair, new_id):
    new_ids = []
    i = 0

    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            new_ids.append(new_id)
            i += 2
        else:
            new_ids.append(ids[i])
            i += 1
    return new_ids


def build_vocab(merges):
    vocab = {i: bytes([i]) for i in range(BASE_VOCAB_SIZE)}
    for (left, right), new_id in merges.items():
        vocab[new_id] = vocab[left] + vocab[right]
    return vocab


class BPETokenizer:
    @property
    def bos_id(self):
        return len(self.vocab)

    @property
    def eos_id(self):
        return len(self.vocab) + 1

    @property
    def vocab_size(self):
        return len(self.vocab) + 2

    def __init__(self):
        self.merges = {}
        self.vocab = build_vocab(self.merges)

    def train(
        self,
        text: str,
        vocab_size: int,
        show_progress: bool = False,
    ) -> None:
        if vocab_size < BASE_VOCAB_SIZE:
            raise ValueError("vocab_size must be at least 256 for byte-level BPE")

        ids = list(text.encode("utf-8"))
        merges = {}

        steps = range(BASE_VOCAB_SIZE, vocab_size)
        if show_progress:
            steps = track(steps, description="Training BPE")

        for new_id in steps:
            stats = get_stats(ids)
            if not stats:
                break

            pair = max(stats, key=stats.get)
            ids = merge(ids, pair, new_id)
            merges[pair] = new_id

        self.merges = merges
        self.vocab = build_vocab(merges)

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        ids = list(text.encode("utf-8"))

        while len(ids) >= 2:
            candidates = [pair for pair in pairwise(ids) if pair in self.merges]
            if not candidates:
                break

            pair = min(candidates, key=self.merges.get)
            ids = merge(ids, pair, self.merges[pair])

        if add_bos:
            ids.insert(0, self.bos_id)
        if add_eos:
            ids.append(self.eos_id)

        return ids

    def decode(self, ids: list[int], errors: str = "strict") -> str:
        return b"".join(
            self.vocab[i] for i in ids if i not in (self.bos_id, self.eos_id)
        ).decode("utf-8", errors=errors)

    def save(self, path: str | Path) -> None:
        pairs = list(self.merges)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(pairs, f)

    def load(self, path: str | Path) -> None:
        with open(path, encoding="utf-8") as f:
            pairs = json.load(f)

        if not isinstance(pairs, list):
            raise TypeError("merges must be a list")

        merges = {}
        for new_id, pair in enumerate(pairs, start=BASE_VOCAB_SIZE):
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError(f"merge rule for ID {new_id} must contain two tokens")
            if any(type(i) is not int or not 0 <= i < new_id for i in pair):
                raise ValueError(
                    f"merge rule for ID {new_id} references an invalid token ID"
                )

            key = tuple(pair)
            if key in merges:
                raise ValueError(f"duplicate merge rule {key}")
            merges[key] = new_id

        vocab = build_vocab(merges)
        self.merges = merges
        self.vocab = vocab


def get_batch(
    data: Tensor,
    batch_size: int,
    block_size: int,
) -> tuple[Tensor, Tensor]:
    if data.ndim != 1:
        raise ValueError("data must be a 1D token sequence [N]")
    if batch_size <= 0 or block_size <= 0:
        raise ValueError("batch_size and block_size must be positive integers")
    if len(data) <= block_size:
        raise ValueError(
            "len(data) must be greater than block_size (at least block_size + 1 tokens)"
        )

    starts = torch.randint(0, len(data) - block_size, (batch_size,))
    x = torch.stack([data[s : s + block_size] for s in starts])
    y = torch.stack([data[s + 1 : s + block_size + 1] for s in starts])
    return x, y


if __name__ == "__main__":
    text = "你好，世界！"

    tokenizer = BPETokenizer()
    ids = tokenizer.encode(text, add_bos=True, add_eos=True)

    assert ids[0] == tokenizer.bos_id
    assert ids[-1] == tokenizer.eos_id
    assert ids[1:-1] == tokenizer.encode(text)
    assert tokenizer.decode(ids) == text

    print("Special token check passed")
