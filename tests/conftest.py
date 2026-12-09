import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from minilm.checkpoint import Bundle  # noqa: E402
from minilm.dataset import parse_corpus  # noqa: E402
from minilm.engine import LanguageEngine  # noqa: E402
from minilm.generation import SamplingConfig  # noqa: E402
from minilm.training import TrainConfig, train  # noqa: E402

TINY_CORPUS = """
# comment line
## animals
The cat sat on the mat. The dog runs in the park. Cats and dogs are friendly pets.

Bees make sweet honey. Birds sing in the trees.

## technology
The computer runs programs. The internet connects computers around the world.

A robot is a machine that can work. Phones are small computers.
"""

SMALL_MODEL = {"block_size": 16, "d_model": 32, "n_heads": 2, "n_layers": 2, "d_ff": 64, "dropout": 0.0}


@pytest.fixture(scope="session")
def documents():
    return parse_corpus(TINY_CORPUS)


@pytest.fixture(scope="session")
def trained(documents):
    return train(
        documents,
        model_overrides=SMALL_MODEL,
        config=TrainConfig(steps=150, batch_size=8, eval_every=0, val_fraction=0.0, learning_rate=3e-3),
        log=lambda _msg: None,
    )


@pytest.fixture()
def engine(trained):
    bundle = Bundle(trained.model, trained.vocab, trained.topics, trained.metrics)
    return LanguageEngine(bundle, SamplingConfig(seed=0))
