"""Text cleaning, tokenization and detokenization.

The model works at the *word* level: every word and every punctuation mark is
one token. Text is lower-cased before it reaches the model so that "The" and
"the" share one vocabulary entry.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable, Sequence

PUNCTUATION = frozenset({".", ",", "!", "?", ";", ":"})
SENTENCE_END = frozenset({".", "!", "?"})

_QUOTE_MAP = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'})
_DISALLOWED_CHARS = re.compile(r"[^a-z0-9'.,!?;:\s]")
_WHITESPACE = re.compile(r"\s+")
_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?|[.,!?;:]")


def clean_text(text: str) -> str:
    """Normalise unicode, lower-case, drop unsupported symbols and squeeze spaces."""
    text = unicodedata.normalize("NFKC", text).translate(_QUOTE_MAP).lower()
    text = text.replace("-", " ")
    text = _DISALLOWED_CHARS.sub(" ", text)
    return _WHITESPACE.sub(" ", text).strip()


def tokenize(text: str, lowercase: bool = True) -> list[str]:
    """Split text into word and punctuation tokens.

    With ``lowercase=False`` the original casing is kept, which is useful for
    showing the user how their sentence was split, e.g.
    ``"The cat sat on the mat"`` -> ``["The", "cat", "sat", "on", "the", "mat"]``.
    """
    if lowercase:
        return _TOKEN_PATTERN.findall(clean_text(text))
    return _TOKEN_PATTERN.findall(unicodedata.normalize("NFKC", text).translate(_QUOTE_MAP))


def is_special(token: str) -> bool:
    """Special tokens such as ``<bos>`` or ``<topic:animals>`` are wrapped in <>."""
    return token.startswith("<") and token.endswith(">")


def is_word(token: str) -> bool:
    return not is_special(token) and token not in PUNCTUATION


def count_words(tokens: Iterable[str]) -> int:
    return sum(1 for token in tokens if is_word(token))


def detokenize(tokens: Sequence[str], paragraph_marker: str = "<bos>") -> str:
    """Turn tokens back into readable text with capitalised sentences.

    ``paragraph_marker`` tokens start a new paragraph; other special tokens
    are dropped.
    """
    paragraphs: list[list[str]] = [[]]
    capitalize_next = True
    for token in tokens:
        if token == paragraph_marker:
            if paragraphs[-1]:
                paragraphs.append([])
            capitalize_next = True
            continue
        if is_special(token):
            continue
        current = paragraphs[-1]
        if token in PUNCTUATION:
            if current:
                current[-1] = current[-1] + token
            capitalize_next = token in SENTENCE_END
            continue
        word = "I" if token == "i" else token
        current.append(word[:1].upper() + word[1:] if capitalize_next else word)
        capitalize_next = False
    return "\n\n".join(" ".join(words) for words in paragraphs if words)
