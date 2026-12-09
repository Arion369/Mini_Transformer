import pytest
import torch

from minilm.checkpoint import load_bundle, save_bundle
from minilm.generation import (
    SamplingConfig,
    apply_repetition_penalty,
    banned_ngram_tokens,
    generate,
    predict_next_words,
    sample_next,
)
from minilm.intent import Intent
from minilm.model import MiniTransformerLM, ModelConfig, SinusoidalPositionalEncoding
from minilm.preprocessing import SENTENCE_END, count_words


def _model(**overrides):
    params = dict(vocab_size=30, block_size=8, d_model=16, n_heads=2, n_layers=2, d_ff=32, dropout=0.0)
    params.update(overrides)
    torch.manual_seed(0)
    return MiniTransformerLM(ModelConfig(**params))


def test_forward_shapes_loss_and_attention():
    model = _model()
    ids = torch.randint(0, 30, (3, 8))
    out = model(ids, targets=ids, return_attention=True)
    assert out.logits.shape == (3, 8, 30)
    assert out.loss is not None and out.loss.item() > 0
    assert len(out.attentions) == 2 and out.attentions[0].shape == (3, 2, 8, 8)
    # attention rows are probability distributions and never look ahead
    assert torch.allclose(out.attentions[0].sum(-1), torch.ones(3, 2, 8), atol=1e-5)
    assert torch.all(torch.triu(out.attentions[0][0, 0], diagonal=1) == 0)


def test_causal_masking_future_tokens_do_not_affect_past():
    model = _model().eval()
    a = torch.tensor([[1, 2, 3, 4, 5, 6]])
    b = torch.tensor([[1, 2, 3, 9, 9, 9]])
    assert torch.allclose(model(a).logits[0, :3], model(b).logits[0, :3], atol=1e-6)


def test_output_layer_is_tied_to_embeddings():
    model = _model()
    assert model.output_layer.weight is model.token_embedding.embedding.weight


def test_positional_encoding_values():
    pe = SinusoidalPositionalEncoding(block_size=4, d_model=6).pe
    assert torch.allclose(pe[0], torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0, 1.0]))
    assert torch.isclose(pe[1, 0], torch.sin(torch.tensor(1.0)))


def test_model_rejects_bad_config_and_inputs():
    with pytest.raises(ValueError):
        ModelConfig(vocab_size=10, d_model=10, n_heads=3)
    with pytest.raises(ValueError):
        _model()(torch.zeros(1, 9, dtype=torch.long))


def test_training_reduces_loss_on_tiny_batch():
    model = _model()
    ids = torch.randint(0, 30, (4, 8))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    first = model(ids, ids).loss.item()
    for _ in range(60):
        loss = model(ids[:, :-1], ids[:, 1:]).loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < first / 3


def test_banned_ngram_tokens():
    assert banned_ngram_tokens([1, 2, 3, 1, 2], n=3) == {3}
    assert banned_ngram_tokens([1, 2], n=3) == set()


def test_sampling_config_validation():
    with pytest.raises(ValueError):
        SamplingConfig(top_p=0)
    with pytest.raises(ValueError):
        SamplingConfig(repetition_penalty=0.5)


def test_repetition_penalty_lowers_repeated_tokens_scaled_by_count():
    logits = torch.tensor([2.0, -1.0, 3.0, 1.0])
    out = apply_repetition_penalty(logits, [0, 1, 2, 2], penalty=2.0, exempt_ids=frozenset({3}))
    assert torch.allclose(out, torch.tensor([1.0, -2.0, 0.75, 1.0]))
    assert torch.equal(logits, torch.tensor([2.0, -1.0, 3.0, 1.0]))  # input not mutated
    assert apply_repetition_penalty(logits, [0], penalty=1.0) is logits


def test_repetition_penalty_breaks_a_greedy_loop():
    # A model whose preferences alone would loop: token 5 is always best.
    logits = torch.zeros(10)
    logits[5], logits[6] = 2.0, 1.5
    cfg = SamplingConfig(temperature=0, repetition_penalty=1.5)
    first = sample_next(apply_repetition_penalty(logits, [], 1.5), cfg, set(), None)
    second = sample_next(apply_repetition_penalty(logits, [5], 1.5), cfg, set(), None)
    assert (first, second) == (5, 6)


def test_predict_next_words_returns_sorted_probabilities(trained):
    ids = [trained.vocab.bos_id] + trained.vocab.encode(["the", "cat", "sat", "on", "the"])
    preds = predict_next_words(trained.model, trained.vocab, ids, k=3)
    assert len(preds) == 3
    assert preds[0][0] == "mat"  # learned from "the cat sat on the mat"
    assert all(p1 >= p2 for (_, p1), (_, p2) in zip(preds, preds[1:]))
    assert all(not w.startswith("<") for w, _ in preds)


def test_generate_respects_min_words_and_sentence_end(trained):
    vocab = trained.vocab
    prefix = [vocab.bos_id]
    new_ids = generate(
        trained.model, vocab, prefix, min_words=30, max_new_tokens=200,
        stop_at_sentence_end=True, paragraph_prefix=prefix, sampling=SamplingConfig(seed=3),
    )
    tokens = vocab.decode(new_ids)
    assert count_words(tokens) >= 30
    assert tokens[-1] in SENTENCE_END
    with pytest.raises(ValueError):
        generate(trained.model, vocab, [])


def test_engine_completion_and_generation(engine):
    completion = engine.complete("The cat sat on the")
    assert completion.text.startswith("The cat sat on the")
    assert completion.text[-1] in ".!?"

    passage = engine.respond("Write 40 words about computers")
    assert passage.intent is Intent.GENERATE
    assert passage.topic == "technology"
    assert 40 <= passage.word_count <= 120


def test_engine_inspection(engine):
    report = engine.analyze("The cat flew")
    assert report.raw_tokens == ["The", "cat", "flew"]
    assert report.unknown == ["flew"]
    assert engine.word_vector("cat").shape == (32,)
    assert len(engine.similar_words("cat", k=3)) == 3
    with pytest.raises(KeyError):
        engine.word_vector("zebra")


def test_engine_attention_maps(engine):
    tokens, weights = engine.attention("The cat sat")
    assert tokens[0] == "<bos>" and tokens[-3:] == ["the", "cat", "sat"]
    assert weights.shape == (2, 2, len(tokens), len(tokens))
    assert torch.allclose(weights.sum(-1), torch.ones(2, 2, len(tokens)), atol=1e-5)
    with pytest.raises(ValueError):
        engine.attention("   ")


def test_checkpoint_roundtrip(tmp_path, trained):
    path = save_bundle(tmp_path / "m.pt", trained.model, trained.vocab, trained.topics, {"x": 1.0})
    bundle = load_bundle(path)
    ids = torch.tensor([[trained.vocab.bos_id, 5, 6]])
    assert torch.allclose(bundle.model(ids).logits, trained.model(ids).logits)
    assert bundle.vocab.tokens == trained.vocab.tokens
    assert bundle.metrics == {"x": 1.0}
    with pytest.raises(FileNotFoundError):
        load_bundle(tmp_path / "missing.pt")
