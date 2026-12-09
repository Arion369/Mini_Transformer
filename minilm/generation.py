"""Next-word prediction and autoregressive text generation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Sequence

import torch

from .model import MiniTransformerLM
from .preprocessing import PUNCTUATION, SENTENCE_END
from .vocab import Vocabulary


@dataclass(frozen=True)
class SamplingConfig:
    temperature: float = 0.8
    top_k: int = 20
    top_p: float = 0.92
    no_repeat_ngram: int = 4  # forbid repeating any 4-gram already generated (0 = off)
    repetition_penalty: float = 1.3  # >1 discourages recently generated words (1 = off)
    repetition_window: int = 24  # how many recent generated tokens the penalty looks at
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.temperature < 0:
            raise ValueError("temperature must be >= 0 (0 means greedy)")
        if self.top_k < 0 or not 0.0 < self.top_p <= 1.0 or self.no_repeat_ngram < 0:
            raise ValueError("invalid top_k / top_p / no_repeat_ngram")
        if self.repetition_penalty < 1.0 or self.repetition_window < 0:
            raise ValueError("repetition_penalty must be >= 1 and repetition_window >= 0")


@torch.no_grad()
def next_token_logits(model: MiniTransformerLM, ids: Sequence[int]) -> torch.Tensor:
    """Logits for the token that follows ``ids`` (context cropped to block_size)."""
    if not ids:
        raise ValueError("Context must contain at least one token")
    model.eval()
    device = next(model.parameters()).device
    context = torch.tensor([list(ids)[-model.config.block_size :]], dtype=torch.long, device=device)
    return model(context).logits[0, -1].float().cpu()


def predict_next_words(
    model: MiniTransformerLM, vocab: Vocabulary, context_ids: Sequence[int], k: int = 5
) -> list[tuple[str, float]]:
    """The ``k`` most probable next tokens (special tokens excluded) with probabilities."""
    logits = next_token_logits(model, context_ids)
    for idx in vocab.special_ids():
        logits[idx] = float("-inf")
    probs = torch.softmax(logits, dim=-1)
    top = torch.topk(probs, k=min(k, len(vocab)))
    return [(vocab.id_to_token(i), p) for p, i in zip(top.values.tolist(), top.indices.tolist())]


def banned_ngram_tokens(ids: Sequence[int], n: int) -> set[int]:
    """Tokens that would complete an n-gram already present in ``ids``."""
    if n <= 0 or len(ids) < n:
        return set()
    prefix = tuple(ids[len(ids) - n + 1 :])
    return {
        ids[i + n - 1]
        for i in range(len(ids) - n + 1)
        if tuple(ids[i : i + n - 1]) == prefix
    }


def apply_repetition_penalty(
    logits: torch.Tensor,
    recent_ids: Sequence[int],
    penalty: float,
    exempt_ids: frozenset[int] = frozenset(),
) -> torch.Tensor:
    """Return logits where recently used tokens are less likely.

    CTRL-style penalty scaled by how often a token occurred: a positive
    logit is divided by ``penalty ** count``, a negative one multiplied by it,
    so the token's probability always goes down. ``exempt_ids`` (e.g.
    punctuation) are left alone so sentences can still end normally.
    """
    if penalty == 1.0 or not recent_ids:
        return logits
    counts = Counter(i for i in recent_ids if i not in exempt_ids)
    if not counts:
        return logits
    ids = torch.tensor(list(counts), dtype=torch.long)
    factors = torch.tensor([penalty ** c for c in counts.values()], dtype=logits.dtype)
    selected = logits[ids]
    adjusted = logits.clone()
    adjusted[ids] = torch.where(selected > 0, selected / factors, selected * factors)
    return adjusted


def _filter_logits(logits: torch.Tensor, config: SamplingConfig) -> torch.Tensor:
    if config.top_k:
        kth = torch.topk(logits, k=min(config.top_k, logits.numel())).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if config.top_p < 1.0:
        sorted_logits, order = torch.sort(logits, descending=True)
        cumulative = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
        remove = cumulative - torch.softmax(sorted_logits, dim=-1) > config.top_p
        logits = logits.clone()
        logits[order[remove]] = float("-inf")
    return logits


def sample_next(
    logits: torch.Tensor,
    config: SamplingConfig,
    banned: set[int],
    generator: torch.Generator | None,
) -> int:
    logits = logits.clone()
    if banned:
        logits[list(banned)] = float("-inf")
    if torch.isinf(logits).all():
        raise RuntimeError("Every token was banned; cannot sample")
    if config.temperature == 0:
        return int(torch.argmax(logits))
    filtered = _filter_logits(logits / config.temperature, config)
    probs = torch.softmax(filtered, dim=-1)
    return int(torch.multinomial(probs, num_samples=1, generator=generator))


def generate(
    model: MiniTransformerLM,
    vocab: Vocabulary,
    prefix_ids: Sequence[int],
    *,
    min_words: int = 0,
    max_new_tokens: int = 200,
    stop_at_sentence_end: bool = False,
    paragraph_prefix: Sequence[int] = (),
    sampling: SamplingConfig = SamplingConfig(),
) -> list[int]:
    """Generate tokens one at a time and return only the new IDs.

    * Stops at ``<eos>`` once ``min_words`` words exist. An earlier ``<eos>``
      starts a new paragraph with ``paragraph_prefix`` (e.g. ``<bos> <topic>``)
      so long passages stay on topic; without a prefix ``<eos>`` is banned.
    * ``stop_at_sentence_end`` stops at the first ". ! ?" after ``min_words``.
    * ``max_new_tokens`` is a hard safety limit.
    """
    if not prefix_ids:
        raise ValueError("prefix_ids must not be empty")
    generator = None
    if sampling.seed is not None:
        generator = torch.Generator().manual_seed(sampling.seed)

    always_banned = set(vocab.special_ids()) - {vocab.eos_id}
    exempt = vocab.special_ids() | frozenset(vocab.token_to_id(p) for p in PUNCTUATION if p in vocab)
    ids = list(prefix_ids)
    new_ids: list[int] = []
    words = 0
    while len(new_ids) < max_new_tokens:
        banned = always_banned | banned_ngram_tokens(ids, sampling.no_repeat_ngram)
        if words < min_words and not paragraph_prefix:
            banned.add(vocab.eos_id)
        recent = new_ids[-sampling.repetition_window :] if sampling.repetition_window else []
        logits = apply_repetition_penalty(
            next_token_logits(model, ids), recent, sampling.repetition_penalty, exempt
        )
        token = sample_next(logits, sampling, banned, generator)

        if token == vocab.eos_id:
            if words >= min_words:
                break
            ids.extend(paragraph_prefix)
            new_ids.extend(paragraph_prefix)
            continue

        ids.append(token)
        new_ids.append(token)
        text = vocab.id_to_token(token)
        if text not in PUNCTUATION:
            words += 1
        if stop_at_sentence_end and text in SENTENCE_END and words >= min_words:
            break
    return new_ids
