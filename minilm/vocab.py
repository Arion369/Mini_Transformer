"""Vocabulary: maps every token to a unique integer ID and back."""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Sequence

PAD = "<pad>"
UNK = "<unk>"
BOS = "<bos>"
EOS = "<eos>"
SPECIAL_TOKENS: tuple[str, ...] = (PAD, UNK, BOS, EOS)


def topic_token(topic: str) -> str:
    return f"<topic:{topic}>"


class Vocabulary:
    """Immutable token <-> id lookup table."""

    def __init__(self, tokens: Sequence[str]) -> None:
        if len(set(tokens)) != len(tokens):
            raise ValueError("Vocabulary tokens must be unique")
        missing = [tok for tok in SPECIAL_TOKENS if tok not in tokens]
        if missing:
            raise ValueError(f"Vocabulary is missing special tokens: {missing}")
        self._itos: tuple[str, ...] = tuple(tokens)
        self._stoi: dict[str, int] = {tok: idx for idx, tok in enumerate(self._itos)}

    @classmethod
    def build(
        cls,
        token_lists: Iterable[Sequence[str]],
        extra_tokens: Sequence[str] = (),
        min_freq: int = 1,
    ) -> "Vocabulary":
        """Build a vocabulary; frequent words get small IDs (ties broken alphabetically)."""
        if min_freq < 1:
            raise ValueError("min_freq must be >= 1")
        counts = Counter(tok for tokens in token_lists for tok in tokens)
        reserved = list(SPECIAL_TOKENS) + [t for t in extra_tokens if t not in SPECIAL_TOKENS]
        reserved_set = set(reserved)
        words = sorted(
            (w for w, c in counts.items() if c >= min_freq and w not in reserved_set),
            key=lambda w: (-counts[w], w),
        )
        return cls(reserved + words)

    def __len__(self) -> int:
        return len(self._itos)

    def __contains__(self, token: object) -> bool:
        return token in self._stoi

    @property
    def tokens(self) -> tuple[str, ...]:
        return self._itos

    @property
    def pad_id(self) -> int:
        return self._stoi[PAD]

    @property
    def unk_id(self) -> int:
        return self._stoi[UNK]

    @property
    def bos_id(self) -> int:
        return self._stoi[BOS]

    @property
    def eos_id(self) -> int:
        return self._stoi[EOS]

    def token_to_id(self, token: str) -> int:
        return self._stoi.get(token, self.unk_id)

    def id_to_token(self, idx: int) -> str:
        if not 0 <= idx < len(self._itos):
            raise IndexError(f"Token id {idx} is outside the vocabulary")
        return self._itos[idx]

    def encode(self, tokens: Sequence[str]) -> list[int]:
        return [self.token_to_id(tok) for tok in tokens]

    def decode(self, ids: Sequence[int]) -> list[str]:
        return [self.id_to_token(int(i)) for i in ids]

    def special_ids(self) -> frozenset[int]:
        """IDs of every <...> token (pad, unk, bos, eos and topic tokens)."""
        return frozenset(i for i, t in enumerate(self._itos) if t.startswith("<") and t.endswith(">"))
