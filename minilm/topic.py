"""Keyword-based topic detection used to steer generation.

Each topic in the corpus gets a word-frequency profile. A prompt is scored per
topic by summing log-likelihood ratios ``log p(word | topic) / p(word)`` over
its content words, i.e. how much more typical each word is of that topic than
of the corpus as a whole.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Mapping, Sequence

from .dataset import Document
from .preprocessing import is_word, tokenize

STOPWORDS = frozenset(
    """
    a about all also an and any are as at be because been but by can could do does
    for from give has have he her here him his how i in into is it its me more most
    my no not of on or our out please she should so some such tell than that the
    their them then there these they this to up us very was we were what when where
    which while who why will with would write you your generate describe explain
    words word sentence sentences paragraph story complete
    """.split()
)

_SMOOTHING = 0.5
_NAME_BONUS = 4.0


def content_words(text: str) -> list[str]:
    return [t for t in tokenize(text) if is_word(t) and t not in STOPWORDS]


class TopicDetector:
    def __init__(self, counts: Mapping[str, Mapping[str, int]]) -> None:
        if not counts:
            raise ValueError("TopicDetector needs at least one topic")
        self._counts = {topic: dict(words) for topic, words in counts.items()}
        self._totals = {topic: sum(words.values()) for topic, words in self._counts.items()}
        overall: Counter[str] = Counter()
        for words in self._counts.values():
            overall.update(words)
        self._overall = dict(overall)
        self._overall_total = sum(overall.values())
        self._vocab_size = max(len(overall), 1)

    @classmethod
    def from_documents(cls, documents: Sequence[Document]) -> "TopicDetector":
        counts: dict[str, Counter[str]] = {}
        for doc in documents:
            counts.setdefault(doc.topic, Counter()).update(content_words(doc.text))
        return cls(counts)

    @property
    def topics(self) -> list[str]:
        return sorted(self._counts)

    def to_dict(self) -> dict[str, dict[str, int]]:
        return {topic: dict(words) for topic, words in self._counts.items()}

    def _word_score(self, word: str, topic: str) -> float:
        p_topic = (self._counts[topic].get(word, 0) + _SMOOTHING) / (
            self._totals[topic] + _SMOOTHING * self._vocab_size
        )
        p_all = (self._overall[word] + _SMOOTHING) / (
            self._overall_total + _SMOOTHING * self._vocab_size
        )
        return math.log(p_topic / p_all)

    def scores(self, text: str) -> dict[str, float]:
        words = content_words(text)
        result: dict[str, float] = {}
        for topic in self._counts:
            score = 0.0
            for word in words:
                if word in self._overall:
                    score += self._word_score(word, topic)
                if word == topic or word + "s" == topic or word == topic + "s":
                    score += _NAME_BONUS
            result[topic] = score
        return result

    def detect(self, text: str) -> str | None:
        """Best matching topic, or ``None`` when no known content word is present."""
        scores = self.scores(text)
        best = max(scores, key=lambda t: scores[t])
        return best if scores[best] > 0 else None
