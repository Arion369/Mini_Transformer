"""Loading the corpus and turning it into training batches."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch

from .preprocessing import tokenize
from .vocab import Vocabulary, topic_token


@dataclass(frozen=True)
class Document:
    topic: str
    text: str


def parse_corpus(raw: str) -> list[Document]:
    """Parse the corpus format: ``## topic`` headers, blank-line separated paragraphs."""
    documents: list[Document] = []
    topic: str | None = None
    buffer: list[str] = []

    def flush() -> None:
        if not buffer:
            return
        if topic is None:
            raise ValueError("Corpus paragraph found before any '## <topic>' header")
        documents.append(Document(topic=topic, text=" ".join(buffer)))
        buffer.clear()

    for line_no, line in enumerate(raw.splitlines(), start=1):
        stripped = line.strip()
        if stripped.startswith("## "):
            flush()
            topic = stripped[3:].strip().lower()
            if not topic or " " in topic:
                raise ValueError(f"Line {line_no}: topic names must be a single word")
        elif stripped.startswith("#"):
            continue
        elif not stripped:
            flush()
        else:
            buffer.append(stripped)
    flush()
    if not documents:
        raise ValueError("Corpus contains no paragraphs")
    return documents


def load_corpus(path: str | Path) -> list[Document]:
    return parse_corpus(Path(path).read_text(encoding="utf-8"))


def topics_of(documents: Sequence[Document]) -> list[str]:
    return sorted({doc.topic for doc in documents})


def build_vocabulary(documents: Sequence[Document]) -> Vocabulary:
    topic_tokens = [topic_token(t) for t in topics_of(documents)]
    return Vocabulary.build((tokenize(doc.text) for doc in documents), extra_tokens=topic_tokens)


def encode_document(doc: Document, vocab: Vocabulary, with_topic: bool) -> list[int]:
    """``<bos> [<topic:x>] words... <eos>`` as token IDs."""
    prefix = [vocab.bos_id]
    if with_topic:
        prefix.append(vocab.token_to_id(topic_token(doc.topic)))
    return prefix + vocab.encode(tokenize(doc.text)) + [vocab.eos_id]


def build_token_stream(documents: Sequence[Document], vocab: Vocabulary) -> torch.Tensor:
    """Concatenate every document twice: once with its topic token, once without.

    The topic-tagged copy teaches the model topic-conditioned generation; the
    untagged copy lets it continue prompts whose topic is unknown.
    """
    ids: list[int] = []
    for doc in documents:
        ids.extend(encode_document(doc, vocab, with_topic=True))
        ids.extend(encode_document(doc, vocab, with_topic=False))
    return torch.tensor(ids, dtype=torch.long)


def split_documents(
    documents: Sequence[Document], val_fraction: float, seed: int
) -> tuple[list[Document], list[Document]]:
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError("val_fraction must be in [0, 1)")
    shuffled = list(documents)
    random.Random(seed).shuffle(shuffled)
    n_val = int(round(len(shuffled) * val_fraction))
    return shuffled[n_val:], shuffled[:n_val]


def get_batch(
    stream: torch.Tensor, block_size: int, batch_size: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random windows of ``block_size`` tokens; targets are inputs shifted by one."""
    max_start = len(stream) - block_size - 1
    if max_start < 0:
        raise ValueError(f"Token stream ({len(stream)}) is shorter than block_size + 1")
    starts = torch.randint(0, max_start + 1, (batch_size,), generator=generator)
    x = torch.stack([stream[s : s + block_size] for s in starts.tolist()])
    y = torch.stack([stream[s + 1 : s + block_size + 1] for s in starts.tolist()])
    return x, y
