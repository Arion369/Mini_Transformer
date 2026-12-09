"""Training loop (kept separate from the CLI so tests can call it directly)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable, Sequence

import torch

from .dataset import Document, build_token_stream, build_vocabulary, get_batch, split_documents
from .model import MiniTransformerLM, ModelConfig
from .topic import TopicDetector
from .vocab import Vocabulary


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 1000
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 0.1
    warmup_steps: int = 100
    grad_clip: float = 1.0
    eval_every: int = 200
    eval_batches: int = 20
    val_fraction: float = 0.1
    seed: int = 42


@dataclass(frozen=True)
class TrainResult:
    model: MiniTransformerLM
    vocab: Vocabulary
    topics: TopicDetector
    metrics: dict[str, float]


def _lr_at(step: int, config: TrainConfig) -> float:
    """Linear warm-up followed by cosine decay to 10% of the peak rate."""
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / config.warmup_steps
    progress = (step - config.warmup_steps) / max(1, config.steps - config.warmup_steps)
    return config.learning_rate * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


@torch.no_grad()
def estimate_loss(
    model: MiniTransformerLM, stream: torch.Tensor, config: TrainConfig, generator: torch.Generator
) -> float | None:
    if len(stream) <= model.config.block_size + 1:
        return None
    model.eval()
    losses = []
    for _ in range(config.eval_batches):
        x, y = get_batch(stream, model.config.block_size, config.batch_size, generator)
        losses.append(model(x, y).loss.item())
    model.train()
    return sum(losses) / len(losses)


def train(
    documents: Sequence[Document],
    model_overrides: dict[str, int | float] | None = None,
    config: TrainConfig = TrainConfig(),
    log: Callable[[str], None] = print,
) -> TrainResult:
    torch.manual_seed(config.seed)
    vocab = build_vocabulary(documents)  # vocabulary covers the full corpus
    train_docs, val_docs = split_documents(documents, config.val_fraction, config.seed)
    train_stream = build_token_stream(train_docs, vocab)
    val_stream = build_token_stream(val_docs, vocab) if val_docs else torch.empty(0, dtype=torch.long)

    model_config = ModelConfig(vocab_size=len(vocab), **(model_overrides or {}))
    model = MiniTransformerLM(model_config)
    log(
        f"vocab={len(vocab)} tokens | train tokens={len(train_stream)} | "
        f"val tokens={len(val_stream)} | parameters={model.num_parameters():,}"
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    batch_gen = torch.Generator().manual_seed(config.seed)
    eval_gen = torch.Generator().manual_seed(config.seed + 1)
    metrics: dict[str, float] = {}
    started = time.perf_counter()
    model.train()
    for step in range(config.steps):
        for group in optimizer.param_groups:
            group["lr"] = _lr_at(step, config)
        x, y = get_batch(train_stream, model_config.block_size, config.batch_size, batch_gen)
        loss = model(x, y).loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()

        is_last = step == config.steps - 1
        if config.eval_every and (step % config.eval_every == 0 or is_last):
            train_loss = estimate_loss(model, train_stream, config, eval_gen)
            val_loss = estimate_loss(model, val_stream, config, eval_gen)
            val_text = f"{val_loss:.3f} (ppl {math.exp(val_loss):.1f})" if val_loss is not None else "n/a"
            log(
                f"step {step:5d} | train loss {train_loss:.3f} (ppl {math.exp(train_loss):.1f}) "
                f"| val loss {val_text} | {time.perf_counter() - started:.0f}s"
            )
            metrics = {"step": float(step + 1), "train_loss": float(train_loss)}
            if val_loss is not None:
                metrics["val_loss"] = float(val_loss)

    model.eval()
    return TrainResult(model, vocab, TopicDetector.from_documents(documents), metrics)
