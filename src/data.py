"""Dataset helpers: read text, build a tokenized corpus, and serve
causal-LM training samples (input = tokens, target = tokens shifted by 1)."""
from __future__ import annotations

from typing import Iterable

import torch
from torch.utils.data import Dataset

from .tokenizer import Tokenizer


def load_texts(path: str) -> list[str]:
    """Read a text file, returning one string per non-empty line.

    Lines are treated as independent documents (the corpus is concatenated
    afterwards, so document boundaries do not matter much).
    """
    with open(path, "r", encoding="utf-8") as f:
        texts = [line.strip() for line in f if line.strip()]
    return texts


def tokenize_corpus(texts: Iterable[str], tokenizer: Tokenizer) -> list[int]:
    ids: list[int] = []
    for text in texts:
        ids.extend(tokenizer.encode(text + "\n"))
    return ids


class CharDataset(Dataset):
    """Sliding chunks of fixed length from a flat token sequence."""

    def __init__(self, tokens: list[int], seq_len: int):
        self.tokens = tokens
        self.seq_len = seq_len

    def __len__(self) -> int:
        return max(0, len(self.tokens) - self.seq_len)

    def __getitem__(self, idx: int):
        x = self.tokens[idx : idx + self.seq_len]
        y = self.tokens[idx + 1 : idx + self.seq_len + 1]
        return (
            torch.tensor(x, dtype=torch.long),
            torch.tensor(y, dtype=torch.long),
        )


def build_dataset(tokens: list[int], seq_len: int, stride: int = 1) -> list[torch.Tensor]:
    """Precompute all (x, y) pairs as a single stacked tensor for fast CPU training."""
    if len(tokens) <= seq_len:
        return []
    xs, ys = [], []
    for i in range(0, len(tokens) - seq_len, stride):
        xs.append(torch.tensor(tokens[i : i + seq_len], dtype=torch.long))
        ys.append(torch.tensor(tokens[i + 1 : i + seq_len + 1], dtype=torch.long))
    return list(zip(xs, ys))
