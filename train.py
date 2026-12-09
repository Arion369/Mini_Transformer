"""Train the mini Transformer on data/corpus.txt and save it to artifacts/model.pt.

Usage:  python train.py [--steps 3000] [--layers 3] [--d-model 128] ...
"""

from __future__ import annotations

import argparse
from pathlib import Path

from minilm.checkpoint import load_bundle, save_bundle
from minilm.dataset import load_corpus, topics_of
from minilm.engine import LanguageEngine
from minilm.generation import SamplingConfig
from minilm.training import TrainConfig, train

ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--corpus", type=Path, default=ROOT / "data" / "corpus.txt")
    p.add_argument("--out", type=Path, default=ROOT / "artifacts" / "model.pt")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--block-size", type=int, default=64)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--d-ff", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.2)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    documents = load_corpus(args.corpus)
    print(f"Loaded {len(documents)} paragraphs across topics: {', '.join(topics_of(documents))}")

    result = train(
        documents,
        model_overrides={
            "block_size": args.block_size,
            "d_model": args.d_model,
            "n_heads": args.heads,
            "n_layers": args.layers,
            "d_ff": args.d_ff,
            "dropout": args.dropout,
        },
        config=TrainConfig(
            steps=args.steps,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            eval_every=args.eval_every,
            val_fraction=args.val_fraction,
            seed=args.seed,
        ),
    )
    path = save_bundle(args.out, result.model, result.vocab, result.topics, result.metrics)
    print(f"\nSaved model to {path}")

    engine = LanguageEngine(load_bundle(path), SamplingConfig(seed=args.seed))
    print("\nSample outputs:")
    for prompt in ("The cat sat on the", "Bees fly from", "Write 100 words about flowers"):
        print(f"\n> {prompt}\n{engine.respond(prompt).text}")


if __name__ == "__main__":
    main()
