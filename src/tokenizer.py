"""From-scratch byte-level BPE tokenizer (GPT-2 style), no runtime downloads.

Provides train/encode/decode and JSON save/load, plus special tokens.
Self-contained so the project runs offline once `regex` is installed.
"""
from __future__ import annotations

import json
import regex as re  # `regex` supports \p{L} Unicode property escapes (used in PATTERN)
from collections import Counter
from functools import lru_cache

# Default GPT-2 regex pre-tokenizer (Unicode-aware).
PATTERN = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def get_pairs(word: tuple) -> set:
    return {(word[i], word[i + 1]) for i in range(len(word) - 1)}


class Tokenizer:
    def __init__(
        self,
        vocab_size: int = 32000,
        special_tokens: dict[str, int] | None = None,
        pattern: str = PATTERN,
    ):
        self.vocab_size = vocab_size
        self.pattern = pattern
        self.byte_encoder = bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}

        # special tokens: name -> id (reserved at the front)
        self.specials: dict[str, int] = dict(special_tokens or {})
        self.encoder: dict[str, int] = {}
        self.decoder: dict[int, str] = {}
        self.merges: list[tuple[str, str]] = []
        self.bpe_ranks: dict[tuple[str, str], int] = {}
        self.cache: dict[str, tuple] = {}
        self._init_base_vocab()

    def _init_base_vocab(self) -> None:
        # reserve ids for specials first
        for name, tid in sorted(self.specials.items(), key=lambda kv: kv[1]):
            self.encoder[name] = tid
            self.decoder[tid] = name
        # byte base chars come after specials
        start = len(self.specials)
        for i, ch in enumerate(self.byte_encoder.values()):
            tid = start + i
            self.encoder[ch] = tid
            self.decoder[tid] = ch

    # -- training ---------------------------------------------------------

    def train(self, texts, min_frequency: int = 1, verbose: bool = False) -> None:
        # pre-tokenize whole corpus into words of base symbols
        word_lists: list[list[str]] = []
        for text in texts:
            for tok in re.findall(self.pattern, text):
                word = "".join(self.byte_encoder[b] for b in tok.encode("utf-8"))
                word_lists.append(list(word))

        while len(self.encoder) < self.vocab_size:
            pairs = Counter()
            for word in word_lists:
                for i in range(len(word) - 1):
                    pairs[(word[i], word[i + 1])] += 1
            if not pairs:
                break
            best = max(pairs, key=lambda p: pairs[p])
            if pairs[best] < min_frequency:
                break
            a, b = best
            new_symbol = a + b
            self.merges.append((a, b))
            self.encoder[new_symbol] = len(self.encoder)
            self.decoder[len(self.decoder)] = new_symbol
            self.bpe_ranks[(a, b)] = len(self.merges) - 1
            # apply merge across corpus
            for word in word_lists:
                i = 0
                out = []
                while i < len(word):
                    if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                        out.append(new_symbol)
                        i += 2
                    else:
                        out.append(word[i])
                        i += 1
                word[:] = out

        self.vocab_size = len(self.encoder)
        if verbose:
            print(f"Trained tokenizer: {self.vocab_size} tokens")

    # -- BPE --------------------------------------------------------------

    @lru_cache(maxsize=100_000)
    def _bpe(self, token: str) -> tuple:
        word = tuple(token)
        if len(word) < 2:
            return word
        pairs = get_pairs(word)
        while True:
            bigram = min(pairs, key=lambda p: self.bpe_ranks.get(p, float("inf")))
            if bigram not in self.bpe_ranks:
                break
            a, b = bigram
            new_word = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(a, i)
                except ValueError:
                    new_word.extend(word[i:])
                    break
                new_word.extend(word[i:j])
                i = j
                if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                    new_word.append(a + b)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
            pairs = get_pairs(word)
        return word

    # -- API --------------------------------------------------------------

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for tok in re.findall(self.pattern, text):
            if tok in self.specials:
                ids.append(self.specials[tok])
                continue
            mapped = "".join(self.byte_encoder[b] for b in tok.encode("utf-8"))
            ids.extend(self.encoder[s] for s in self._bpe(mapped))
        return ids

    def decode(self, ids: list[int]) -> str:
        text = "".join(self.decoder.get(i, "") for i in ids)
        try:
            return bytearray(self.byte_decoder[c] for c in text).decode("utf-8")
        except (KeyError, UnicodeDecodeError):
            # fall back byte-by-byte
            out = bytearray()
            for c in text:
                if c in self.byte_decoder:
                    out.append(self.byte_decoder[c])
            return out.decode("utf-8", errors="replace")

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "vocab_size": self.vocab_size,
                    "encoder": self.encoder,
                    "merges": self.merges,
                    "specials": self.specials,
                    "pattern": self.pattern,
                },
                f,
                ensure_ascii=False,
            )

    @classmethod
    def load(cls, path: str) -> "Tokenizer":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        tok = cls(vocab_size=d["vocab_size"], special_tokens=d["specials"], pattern=d["pattern"])
        tok.encoder = {str(k): int(v) for k, v in d["encoder"].items()}
        tok.decoder = {int(v): str(k) for k, v in d["encoder"].items()}
        tok.merges = [tuple(m) for m in d["merges"]]
        tok.bpe_ranks = {tuple(m): i for i, m in enumerate(tok.merges)}
        return tok
