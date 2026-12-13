"""Tokenizer tests: round-trip, determinism, special tokens."""

from collections import Counter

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


def _reference_encode(tokenizer, text):
    ids = list(text.encode("utf-8"))
    while True:
        best_pair = None
        best_rank = None
        for pair in zip(ids, ids[1:]):
            rank = tokenizer.merges.get(pair)
            if rank is not None and (best_rank is None or rank < best_rank):
                best_pair, best_rank = pair, rank
        if best_pair is None:
            return ids
        merged = []
        index = 0
        while index < len(ids):
            if index < len(ids) - 1 and (ids[index], ids[index + 1]) == best_pair:
                merged.append(tokenizer.merges[best_pair])
                index += 2
            else:
                merged.append(ids[index])
                index += 1
        ids = merged


def test_heap_encoder_matches_reference_bpe_order():
    corpus = ["abababababa", "aaaaabaaaaab", "banana bandana", "mississippi"] * 30
    tokenizer = BPETokenizer.train(corpus, vocab_size=300)
    for text in corpus + ["aaaaaaa", "abababab", "héllo 日本語"]:
        assert tokenizer.encode(text) == _reference_encode(tokenizer, text)


def test_tokenizer_reaches_requested_vocab_when_corpus_supports_it():
    corpus = ["JagX and JRILICENSE build native intelligence. " * 200] * 8
    tokenizer = BPETokenizer.train(corpus, vocab_size=300)
    assert tokenizer.vocab_size == 300


def _reference_train(texts, vocab_size):
    documents = [list(text.encode("utf-8")) for text in texts if text]
    merges = {}
    for _ in range(vocab_size - 259):
        counts = Counter()
        for document in documents:
            counts.update(zip(document, document[1:]))
        if not counts:
            break
        pair, frequency = counts.most_common(1)[0]
        if frequency < 2:
            break
        new_id = 256 + len(merges)
        merges[pair] = new_id
        merged_documents = []
        for document in documents:
            output = []
            index = 0
            while index < len(document):
                if index < len(document) - 1 and (document[index], document[index + 1]) == pair:
                    output.append(new_id)
                    index += 2
                else:
                    output.append(document[index])
                    index += 1
            merged_documents.append(output)
        documents = merged_documents
    return merges


def test_heap_training_matches_reference_bpe_merges():
    assert BPETokenizer.train(CORPUS, vocab_size=400).merges == _reference_train(CORPUS, 400)
