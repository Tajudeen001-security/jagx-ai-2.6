"""Data pipeline and scoring tests."""

import numpy as np

from jagx.data import batch_iterator, load_shard, prepare, synthetic_corpus
from jagx.evaluate import normalise, score_contains, score_exact


def test_synthetic_corpus_deterministic():
    a = synthetic_corpus(200, seed=7)
    b = synthetic_corpus(200, seed=7)
    assert a == b
    assert len(a) == 200


def test_prepare_writes_shards(tmp_path):
    docs = synthetic_corpus(400, seed=1)
    res = prepare(docs, tmp_path, vocab_size=512, seed=1)
    assert (tmp_path / "train.bin").exists()
    assert (tmp_path / "val.bin").exists()
    assert (tmp_path / "tokenizer.json").exists()
    assert res.train_tokens > 0 and res.val_tokens > 0
    train = load_shard(tmp_path / "train.bin")
    assert train.dtype == np.uint16
    assert isinstance(train, np.memmap)


def test_batch_iterator_shapes(tmp_path):
    docs = synthetic_corpus(400, seed=2)
    prepare(docs, tmp_path, vocab_size=512, seed=2)
    data = load_shard(tmp_path / "train.bin")
    it = batch_iterator(data, batch_size=4, seq_len=16, seed=0)
    x, y = next(it)
    assert x.shape == (4, 16) and y.shape == (4, 16)
    assert np.array_equal(x[:, 1:], y[:, :-1])


def test_normalise():
    assert normalise("  Hello, World!  ") == "hello world"


def test_score_exact():
    assert score_exact("42", "42") == 1.0
    assert score_exact("42\n", "42") == 1.0
    assert score_exact("41", "42") == 0.0
    assert score_exact("", "42") == 0.0


def test_score_contains():
    assert score_contains("The capital is Abuja.", "Abuja") == 1.0
    assert score_contains("Lagos", "Abuja") == 0.0



def test_batch_iterator_restores_sampler_state():
    import numpy as np
    from jagx.data import batch_iterator

    data = np.arange(500, dtype=np.uint16)
    rng = np.random.default_rng(123)
    iterator = batch_iterator(data, batch_size=2, seq_len=8, rng=rng)
    next(iterator)
    saved_state = rng.bit_generator.state
    expected = next(iterator)

    resumed_rng = np.random.default_rng(999)
    resumed_rng.bit_generator.state = saved_state
    resumed_iterator = batch_iterator(data, batch_size=2, seq_len=8, rng=resumed_rng)
    actual = next(resumed_iterator)

    assert np.array_equal(expected[0], actual[0])
    assert np.array_equal(expected[1], actual[1])
