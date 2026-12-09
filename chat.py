"""Interactive prompt loop for the trained mini Transformer.

Usage:  python chat.py [--model artifacts/model.pt] [--temperature 0.8] [--seed N]
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

from minilm.checkpoint import load_bundle
from minilm.engine import LanguageEngine, Response
from minilm.generation import SamplingConfig

ROOT = Path(__file__).resolve().parent

HELP = """
Type any prompt and press Enter. The model decides what to do:
  * an incomplete sentence      -> it completes the sentence
      e.g.  The cat sat on the
  * an instruction or question  -> it writes a passage on that topic
      e.g.  Write 100 words about nature    |    What do bees do?

Commands:
  /next <text>            top-5 most probable next words with probabilities
  /complete <text>        complete an incomplete sentence
  /generate [N] <topic>   generate about N words (default 100) on a topic
  /tokens <text>          show tokenization and vocabulary IDs
  /vector <word>          show the word's embedding vector
  /similar <word>         nearest words in embedding space
  /topics                 list the topics the model was trained on
  /help                   show this help
  /quit                   exit
""".strip()


def _show_tokens(engine: LanguageEngine, text: str) -> None:
    report = engine.analyze(text)
    print(f"Tokens:     {report.raw_tokens}")
    print(f"Normalized: {report.tokens}")
    print(f"Token IDs:  {report.ids}")
    if report.unknown:
        print(f"Unknown (mapped to <unk>): {report.unknown}")


def _show_next(engine: LanguageEngine, text: str) -> None:
    for rank, (word, prob) in enumerate(engine.predict_next(text), start=1):
        print(f"  {rank}. {word:<15} {prob:6.1%}  {'#' * round(prob * 40)}")


def _show_vector(engine: LanguageEngine, word: str) -> None:
    vector = engine.word_vector(word)
    preview = ", ".join(f"{v:+.3f}" for v in vector[:8].tolist())
    print(f"'{word}' -> {len(vector)}-dimensional vector, norm {vector.norm():.3f}")
    print(f"first 8 values: [{preview}, ...]")


def _show_similar(engine: LanguageEngine, word: str) -> None:
    for other, sim in engine.similar_words(word):
        print(f"  {other:<15} cosine {sim:+.3f}")


def _show_generation(engine: LanguageEngine, arg: str) -> None:
    parts = arg.split(maxsplit=1)
    words = 100
    if parts and parts[0].isdigit():
        words = max(10, min(300, int(parts[0])))
        arg = parts[1] if len(parts) > 1 else ""
    if not arg.strip():
        raise ValueError("Usage: /generate [N] <topic>")
    _print_response(engine.generate_about(arg, words))


def _print_response(response: Response) -> None:
    print(response.text)
    meta = f"[{response.intent.value} | topic: {response.topic or 'unknown'} | {response.word_count} words generated]"
    if response.unknown_words:
        meta += f" [unknown words: {', '.join(response.unknown_words)}]"
    print(meta)


def handle(engine: LanguageEngine, line: str) -> bool:
    """Process one line of input. Returns False when the user wants to quit."""
    if not line.startswith("/"):
        _print_response(engine.respond(line))
        return True
    command, _, arg = line.partition(" ")
    command, arg = command.lower(), arg.strip()
    if command in ("/quit", "/exit"):
        return False
    simple: dict[str, Callable[[], None]] = {
        "/help": lambda: print(HELP),
        "/topics": lambda: print(", ".join(engine.topics.topics)),
    }
    with_arg: dict[str, Callable[[LanguageEngine, str], None]] = {
        "/next": _show_next,
        "/complete": lambda e, a: _print_response(e.complete(a)),
        "/generate": _show_generation,
        "/tokens": _show_tokens,
        "/vector": _show_vector,
        "/similar": _show_similar,
    }
    if command in simple:
        simple[command]()
    elif command in with_arg:
        if not arg and command != "/generate":
            raise ValueError(f"Usage: {command} <text>")
        with_arg[command](engine, arg)
    else:
        print(f"Unknown command {command}. Type /help.")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "artifacts" / "model.pt")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument(
        "--repetition-penalty", type=float, default=1.3,
        help="values > 1 discourage repeating recent words; 1 turns it off",
    )
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    bundle = load_bundle(args.model)
    engine = LanguageEngine(
        bundle,
        SamplingConfig(
            temperature=args.temperature,
            top_k=args.top_k,
            repetition_penalty=args.repetition_penalty,
            seed=args.seed,
        ),
    )
    print(f"Mini Transformer LM loaded ({bundle.model.num_parameters():,} parameters, "
          f"{len(bundle.vocab)} tokens). Type /help for commands, /quit to exit.\n")
    while True:
        try:
            # lstrip removes a byte-order mark that Windows pipes may prepend
            line = input("you> ").lstrip("﻿").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        try:
            if not handle(engine, line):
                break
        except (ValueError, KeyError) as exc:
            print(f"Error: {exc}")
        print()


if __name__ == "__main__":
    main()
