"""Decide what the user wants from a free-form prompt."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

DEFAULT_GENERATION_WORDS = 100  # "Write about X" style instructions
DEFAULT_ANSWER_WORDS = 50  # plain questions get a shorter passage
MAX_GENERATION_WORDS = 300

_WORD_COUNT = re.compile(r"\b(\d{1,4})\s*words?\b", re.IGNORECASE)
_INSTRUCTION = re.compile(
    r"^\s*(please\s+)?(write|tell|generate|describe|explain|give|create|compose|say)\b",
    re.IGNORECASE,
)
_SUBJECT = re.compile(r"\b(?:about|on|regarding)\s+(.+)$", re.IGNORECASE)
_QUESTION_START = re.compile(
    r"^\s*(what|why|how|where|when|who|which|can|do|does|is|are)\b", re.IGNORECASE
)


class Intent(Enum):
    COMPLETE = "complete"  # finish an incomplete sentence
    GENERATE = "generate"  # write a passage about a topic


@dataclass(frozen=True)
class ParsedPrompt:
    intent: Intent
    seed_text: str
    target_words: int


def _clamp_words(n: int) -> int:
    return max(10, min(MAX_GENERATION_WORDS, n))


def parse_prompt(raw: str) -> ParsedPrompt:
    """Classify a prompt.

    * Instructions ("Write 100 words about flowers"), questions
      ("What do bees do?") and prompts that request a word count become
      ``GENERATE``; the seed is the subject after "about"/"on" or the whole
      question.
    * Anything else is treated as an incomplete sentence to ``COMPLETE``.
    """
    text = raw.strip()
    if not text:
        raise ValueError("Prompt is empty")

    count_match = _WORD_COUNT.search(text)
    requested = int(count_match.group(1)) if count_match else None
    without_count = _WORD_COUNT.sub(" ", text).strip()

    is_instruction = bool(_INSTRUCTION.match(without_count))
    is_question = without_count.endswith("?") or bool(_QUESTION_START.match(without_count))

    if is_instruction or is_question or requested is not None:
        subject = _SUBJECT.search(without_count)
        seed = subject.group(1) if subject else without_count
        seed = seed.rstrip("?.! ").strip()
        default = DEFAULT_GENERATION_WORDS if is_instruction else DEFAULT_ANSWER_WORDS
        target = _clamp_words(requested if requested is not None else default)
        return ParsedPrompt(Intent.GENERATE, seed, target)

    return ParsedPrompt(Intent.COMPLETE, text, 0)
