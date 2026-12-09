"""A small decoder-only Transformer, written out layer by layer.

Pipeline for a batch of token IDs ``(B, T)``:

1. ``TokenEmbedding``           IDs -> vectors ``(B, T, d_model)``
2. ``SinusoidalPositionalEncoding`` adds word-order information
3. ``n_layers`` x ``TransformerBlock``:
     LayerNorm -> causal multi-head self-attention -> residual
     LayerNorm -> feed-forward network            -> residual
4. Final LayerNorm and a linear output layer giving next-token logits
   ``(B, T, vocab_size)``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    block_size: int = 64  # maximum context length in tokens
    d_model: int = 128  # embedding / hidden size
    n_heads: int = 4
    n_layers: int = 3
    d_ff: int = 512  # hidden size of the feed-forward network
    dropout: float = 0.1

    def __post_init__(self) -> None:
        for name in ("vocab_size", "block_size", "d_model", "n_heads", "n_layers", "d_ff"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


@dataclass(frozen=True)
class LMOutput:
    logits: torch.Tensor  # (B, T, vocab_size)
    loss: torch.Tensor | None
    attentions: tuple[torch.Tensor, ...]  # one (B, heads, T, T) map per layer, if requested


class TokenEmbedding(nn.Module):
    """Looks up a learned vector for each token ID (scaled by sqrt(d_model))."""

    def __init__(self, vocab_size: int, d_model: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.scale = math.sqrt(d_model)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(ids) * self.scale


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sine/cosine position signals from "Attention Is All You Need".

    PE[pos, 2i]   = sin(pos / 10000^(2i / d_model))
    PE[pos, 2i+1] = cos(pos / 10000^(2i / d_model))
    """

    def __init__(self, block_size: int, d_model: int) -> None:
        super().__init__()
        position = torch.arange(block_size, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(block_size, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: d_model // 2])
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[: x.size(1)]


class CausalSelfAttention(nn.Module):
    """Multi-head scaled dot-product attention where a token sees only the past."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model)
        self.proj = nn.Linear(config.d_model, config.d_model)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        mask = torch.tril(torch.ones(config.block_size, config.block_size, dtype=torch.bool))
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, seq_len, d_model = x.shape
        q, k, v = self.qkv(x).split(d_model, dim=2)
        # (B, T, C) -> (B, heads, T, head_dim)
        q, k, v = (
            t.view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2) for t in (q, k, v)
        )
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = self.causal_mask[:seq_len, :seq_len]
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        out = self.attn_dropout(weights) @ v
        out = out.transpose(1, 2).contiguous().view(batch, seq_len, d_model)
        return self.resid_dropout(self.proj(out)), weights


class FeedForward(nn.Module):
    """Position-wise two-layer MLP applied to every token independently."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.d_model, config.d_ff),
            nn.GELU(),
            nn.Linear(config.d_ff, config.d_model),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    """Pre-norm block: x + Attention(LN(x)), then x + FFN(LN(x))."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model)
        self.attention = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.d_model)
        self.feed_forward = FeedForward(config)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        attended, weights = self.attention(self.ln1(x))
        x = x + attended
        x = x + self.feed_forward(self.ln2(x))
        return x, weights


class MiniTransformerLM(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = TokenEmbedding(config.vocab_size, config.d_model)
        self.positional_encoding = SinusoidalPositionalEncoding(config.block_size, config.d_model)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(TransformerBlock(config) for _ in range(config.n_layers))
        self.final_norm = nn.LayerNorm(config.d_model)
        self.output_layer = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.apply(self._init_weights)
        # Weight tying: the output layer reuses the embedding matrix, which
        # halves those parameters and helps a lot on small datasets.
        self.output_layer.weight = self.token_embedding.embedding.weight

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> LMOutput:
        if ids.dim() != 2:
            raise ValueError("ids must have shape (batch, seq_len)")
        if ids.size(1) > self.config.block_size:
            raise ValueError(
                f"Sequence length {ids.size(1)} exceeds block_size {self.config.block_size}"
            )
        x = self.dropout(self.positional_encoding(self.token_embedding(ids)))
        attentions: list[torch.Tensor] = []
        for block in self.blocks:
            x, weights = block(x)
            if return_attention:
                attentions.append(weights.detach())
        logits = self.output_layer(self.final_norm(x))

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return LMOutput(logits=logits, loss=loss, attentions=tuple(attentions))
