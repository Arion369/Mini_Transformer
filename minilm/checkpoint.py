"""Saving and loading a trained model together with its vocabulary and topics."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .model import MiniTransformerLM, ModelConfig
from .topic import TopicDetector
from .vocab import Vocabulary

FORMAT_VERSION = 1


@dataclass(frozen=True)
class Bundle:
    model: MiniTransformerLM
    vocab: Vocabulary
    topics: TopicDetector
    metrics: dict[str, Any]


def save_bundle(
    path: str | Path,
    model: MiniTransformerLM,
    vocab: Vocabulary,
    topics: TopicDetector,
    metrics: dict[str, Any] | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": FORMAT_VERSION,
            "config": model.config.to_dict(),
            "state_dict": model.state_dict(),
            "vocab": list(vocab.tokens),
            "topic_counts": topics.to_dict(),
            "metrics": dict(metrics or {}),
        },
        path,
    )
    return path


def load_bundle(path: str | Path, device: str = "cpu") -> Bundle:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No trained model at {path}. Run `python train.py` first.")
    # weights_only=True refuses arbitrary pickled objects (safe loading).
    data = torch.load(path, map_location=device, weights_only=True)
    if data.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"Unsupported checkpoint format in {path}")
    config = ModelConfig(**data["config"])
    model = MiniTransformerLM(config)
    model.load_state_dict(data["state_dict"])
    model.to(device).eval()
    return Bundle(
        model=model,
        vocab=Vocabulary(data["vocab"]),
        topics=TopicDetector(data["topic_counts"]),
        metrics=data.get("metrics", {}),
    )
