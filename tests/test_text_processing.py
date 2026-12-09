import pytest

from minilm.dataset import build_token_stream, build_vocabulary, get_batch, parse_corpus, split_documents
from minilm.intent import Intent, parse_prompt
from minilm.preprocessing import clean_text, count_words, detokenize, tokenize
from minilm.topic import TopicDetector
from minilm.vocab import BOS, EOS, PAD, UNK, Vocabulary, topic_token

import torch


def test_tokenize_matches_spec_example():
    assert tokenize("The cat sat on the mat", lowercase=False) == ["The", "cat", "sat", "on", "the", "mat"]
    assert tokenize("The cat sat on the mat") == ["the", "cat", "sat", "on", "the", "mat"]


def test_clean_text_normalises_case_symbols_and_spaces():
    assert clean_text("  Hello,   WORLD!! @#  well-known ") == "hello, world!! well known"


def test_tokenize_splits_punctuation_and_keeps_contractions():
    assert tokenize("It's sunny, isn't it?") == ["it's", "sunny", ",", "isn't", "it", "?"]


def test_detokenize_capitalises_and_attaches_punctuation():
    tokens = ["the", "cat", "sat", ".", "i", "smiled", "!", "<bos>", "<topic:x>", "new", "one", "."]
    assert detokenize(tokens) == "The cat sat. I smiled!\n\nNew one."


def test_count_words_ignores_punctuation_and_specials():
    assert count_words(["<bos>", "a", "cat", ".", "<eos>"]) == 2


def test_vocabulary_assigns_unique_ids_and_handles_unknowns():
    vocab = Vocabulary.build([["b", "a", "b"]], extra_tokens=["<topic:t>"])
    assert vocab.tokens[:4] == (PAD, UNK, BOS, EOS)
    assert vocab.token_to_id("b") < vocab.token_to_id("a")  # more frequent -> smaller id
    assert vocab.decode(vocab.encode(["a", "b"])) == ["a", "b"]
    assert vocab.token_to_id("zebra") == vocab.unk_id
    assert vocab.token_to_id("<topic:t>") in vocab.special_ids()


def test_vocabulary_rejects_bad_input():
    with pytest.raises(ValueError):
        Vocabulary(["a", "a"])
    with pytest.raises(ValueError):
        Vocabulary(["a"])
    with pytest.raises(IndexError):
        Vocabulary.build([["a"]]).id_to_token(999)


def test_parse_corpus_reads_topics_and_paragraphs(documents):
    assert [d.topic for d in documents] == ["animals", "animals", "technology", "technology"]
    assert documents[0].text.startswith("The cat sat on the mat.")


@pytest.mark.parametrize("raw", ["", "text before header", "## two words\ntext"])
def test_parse_corpus_errors(raw):
    with pytest.raises(ValueError):
        parse_corpus(raw)


def test_token_stream_contains_tagged_and_untagged_copies(documents):
    vocab = build_vocabulary(documents)
    stream = build_token_stream(documents[:1], vocab).tolist()
    assert stream[0] == vocab.bos_id
    assert stream[1] == vocab.token_to_id(topic_token("animals"))
    assert stream.count(vocab.bos_id) == 2 and stream.count(vocab.eos_id) == 2


def test_get_batch_targets_are_shifted_inputs():
    stream = torch.arange(50)
    x, y = get_batch(stream, block_size=8, batch_size=4, generator=torch.Generator().manual_seed(0))
    assert x.shape == y.shape == (4, 8)
    assert torch.equal(x[:, 1:], y[:, :-1])
    with pytest.raises(ValueError):
        get_batch(torch.arange(5), 8, 1, torch.Generator())


def test_split_documents(documents):
    train_docs, val_docs = split_documents(documents, 0.25, seed=1)
    assert len(train_docs) == 3 and len(val_docs) == 1
    with pytest.raises(ValueError):
        split_documents(documents, 1.0, seed=1)


def test_topic_detector(documents):
    detector = TopicDetector.from_documents(documents)
    assert detector.detect("tell me about cats and honey") == "animals"
    assert detector.detect("computers and the internet") == "technology"
    assert detector.detect("the and of") is None
    assert TopicDetector(detector.to_dict()).topics == ["animals", "technology"]


@pytest.mark.parametrize(
    "prompt, intent, seed, words",
    [
        ("The cat sat on the", Intent.COMPLETE, "The cat sat on the", 0),
        ("Write 100 words about flowers", Intent.GENERATE, "flowers", 100),
        ("Tell me about the ocean.", Intent.GENERATE, "the ocean", 100),
        ("What do bees do?", Intent.GENERATE, "What do bees do", 50),
        ("generate 5000 words on space", Intent.GENERATE, "space", 300),
    ],
)
def test_parse_prompt(prompt, intent, seed, words):
    parsed = parse_prompt(prompt)
    assert (parsed.intent, parsed.seed_text, parsed.target_words) == (intent, seed, words)


def test_parse_prompt_rejects_empty():
    with pytest.raises(ValueError):
        parse_prompt("   ")
