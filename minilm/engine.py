"""High-level API used by the interactive interface."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .checkpoint import Bundle
from .generation import SamplingConfig, generate, predict_next_words
from .intent import Intent, parse_prompt
from .preprocessing import clean_text, count_words, detokenize, is_word, tokenize
from .topic import STOPWORDS
from .vocab import topic_token

MAX_COMPLETION_WORDS = 40


@dataclass(frozen=True)
class TokenReport:
    raw_tokens: list[str]  # tokens as typed, original casing
    tokens: list[str]  # normalised tokens fed to the model
    ids: list[int]
    unknown: list[str]


@dataclass(frozen=True)
class Response:
    intent: Intent
    topic: str | None
    text: str
    word_count: int
    unknown_words: list[str]


class LanguageEngine:
    def __init__(self, bundle: Bundle, sampling: SamplingConfig = SamplingConfig()) -> None:
        self.model = bundle.model
        self.vocab = bundle.vocab
        self.topics = bundle.topics
        self.sampling = sampling

    # ----------------------------------------------------------- inspection
    def analyze(self, text: str) -> TokenReport:
        tokens = tokenize(text)
        return TokenReport(
            raw_tokens=tokenize(text, lowercase=False),
            tokens=tokens,
            ids=self.vocab.encode(tokens),
            unknown=[t for t in tokens if t not in self.vocab],
        )

    def _embedding_matrix(self) -> torch.Tensor:
        return self.model.token_embedding.embedding.weight.detach().cpu()

    def word_vector(self, word: str) -> torch.Tensor:
        token = clean_text(word)
        if token not in self.vocab:
            raise KeyError(f"'{word}' is not in the vocabulary")
        return self._embedding_matrix()[self.vocab.token_to_id(token)].clone()

    def similar_words(self, word: str, k: int = 8) -> list[tuple[str, float]]:
        """Nearest neighbours of a word in embedding space (cosine similarity)."""
        vector = self.word_vector(word)
        matrix = self._embedding_matrix()
        sims = F.cosine_similarity(matrix, vector.unsqueeze(0), dim=1)
        skip = set(self.vocab.special_ids()) | {self.vocab.token_to_id(clean_text(word))}
        ranked = [
            (self.vocab.id_to_token(i), float(sims[i]))
            for i in torch.argsort(sims, descending=True).tolist()
            if i not in skip and is_word(self.vocab.id_to_token(i))
        ]
        return ranked[:k]

    def attention(self, text: str) -> tuple[list[str], torch.Tensor]:
        """Self-attention weights for a prompt.

        Returns the context tokens (including ``<bos>``/topic) and a tensor of
        shape ``(layers, heads, T, T)`` where row ``i`` shows how much token
        ``i`` attends to each earlier token.
        """
        tokens = tokenize(text)
        if not tokens:
            raise ValueError("Enter some text to inspect")
        ids = (self._prefix(self.topics.detect(text)) + self.vocab.encode(tokens))[
            -self.model.config.block_size :
        ]
        self.model.eval()
        with torch.no_grad():
            out = self.model(torch.tensor([ids]), return_attention=True)
        return self.vocab.decode(ids), torch.stack(out.attentions)[:, 0]

    # ----------------------------------------------------------- prediction
    def _prefix(self, topic: str | None) -> list[int]:
        prefix = [self.vocab.bos_id]
        if topic is not None:
            prefix.append(self.vocab.token_to_id(topic_token(topic)))
        return prefix

    def predict_next(self, text: str, k: int = 5) -> list[tuple[str, float]]:
        topic = self.topics.detect(text)
        ids = self._prefix(topic) + self.vocab.encode(tokenize(text))
        return predict_next_words(self.model, self.vocab, ids, k=k)

    def complete(self, text: str) -> Response:
        """Finish an incomplete sentence (stop at the next . ! ?)."""
        tokens = tokenize(text)
        if not tokens:
            raise ValueError("Nothing to complete")
        topic = self.topics.detect(text)
        new_ids = generate(
            self.model,
            self.vocab,
            self._prefix(topic) + self.vocab.encode(tokens),
            min_words=1,
            max_new_tokens=MAX_COMPLETION_WORDS,
            stop_at_sentence_end=True,
            sampling=self.sampling,
        )
        new_tokens = self.vocab.decode(new_ids)
        return Response(
            intent=Intent.COMPLETE,
            topic=topic,
            text=detokenize(tokens + new_tokens),
            word_count=count_words(new_tokens),
            unknown_words=[t for t in tokens if t not in self.vocab],
        )

    def generate_about(self, subject: str, words: int = 100) -> Response:
        """Write roughly ``words`` words about the subject's detected topic."""
        topic = self.topics.detect(subject)
        seed = [
            t for t in tokenize(subject) if is_word(t) and t not in STOPWORDS and t in self.vocab
        ][:2]
        prefix = self._prefix(topic)
        new_ids = generate(
            self.model,
            self.vocab,
            prefix + self.vocab.encode(seed),
            min_words=max(words - len(seed), 1),
            max_new_tokens=words * 3,
            stop_at_sentence_end=True,
            paragraph_prefix=prefix,
            sampling=self.sampling,
        )
        all_tokens = seed + self.vocab.decode(new_ids)
        return Response(
            intent=Intent.GENERATE,
            topic=topic,
            text=detokenize(all_tokens),
            word_count=count_words(all_tokens),
            unknown_words=[
                t
                for t in tokenize(subject)
                if is_word(t) and t not in STOPWORDS and t not in self.vocab
            ],
        )

    def respond(self, prompt: str) -> Response:
        """Understand the intent of a free-form prompt and answer it."""
        parsed = parse_prompt(prompt)
        if parsed.intent is Intent.GENERATE:
            return self.generate_about(parsed.seed_text, parsed.target_words)
        return self.complete(parsed.seed_text)
