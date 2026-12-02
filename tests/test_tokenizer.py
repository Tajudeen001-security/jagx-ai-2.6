"""Tokenizer tests: round-trip, determinism, special tokens."""

from jagx.tokenizer import BPETokenizer


CORPUS = [
    "The engineer designs a circuit carefully.",
    "Question: What is 17 + 25?\nAnswer: 42",
    "JagX AI is built by JagX and JRILICENSE.",
    "héllo wörld — unicode ✓",
] * 20


def test_roundtrip_ascii():
    tok = BPETokenizer.train(CORPUS, vocab_size=400)
    for text in CORPUS[:4]:
        assert tok.decode(tok.encode(text)) == text


def test_roundtrip_unicode():
    tok = BPETokenizer.train(CORPUS, vocab_size=400)
    text = "héllo wörld — unicode ✓ 日本語"
    assert tok.decode(tok.encode(text)) == text


def test_deterministic():
    a = BPETokenizer.train(CORPUS, vocab_size=400)
    b = BPETokenizer.train(CORPUS, vocab_size=400)
    assert a.merges == b.merges


def test_special_tokens():
    tok = BPETokenizer.train(CORPUS, vocab_size=400)
    ids = tok.encode("hi", add_bos=True, add_eos=True)
    assert ids[0] == tok.bos_id
    assert ids[-1] == tok.eos_id
    assert tok.decode(ids) == "hi"


def test_save_load(tmp_path):
    tok = BPETokenizer.train(CORPUS, vocab_size=400)
    p = tmp_path / "tok.json"
    tok.save(p)
    loaded = BPETokenizer.load(p)
    assert loaded.merges == tok.merges
    assert loaded.vocab_size == tok.vocab_size
    text = "Question: What is 9 * 9?\nAnswer: 81"
    assert loaded.decode(loaded.encode(text)) == text


def test_compression():
    tok = BPETokenizer.train(CORPUS, vocab_size=400)
    text = "The engineer designs a circuit carefully."
    assert len(tok.encode(text)) < len(text.encode("utf-8"))
