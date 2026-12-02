"""Server tests using FastAPI's TestClient (no network, no real port)."""

import pytest
import torch
from fastapi.testclient import TestClient

from jagx.config import ModelConfig
from jagx.model import JagXModel
from jagx.tokenizer import BPETokenizer


@pytest.fixture()
def client(tmp_path, monkeypatch):
    from jagx import server

    # Build a tiny checkpoint + tokenizer on disk.
    corpus = ["Question: What is 1 + 1?\nAnswer: 2"] * 50
    tok = BPETokenizer.train(corpus, vocab_size=300)
    tok.save(tmp_path / "tokenizer.json")
    cfg = ModelConfig(vocab_size=tok.vocab_size, d_model=32, n_layers=2,
                      n_heads=4, d_ff=64, max_seq_len=32)
    model = JagXModel(cfg)
    torch.save({"model": model.state_dict(), "model_config": cfg.to_dict(), "step": 0},
               tmp_path / "checkpoint.pt")

    monkeypatch.setattr(server, "CHECKPOINT", str(tmp_path / "checkpoint.pt"))
    monkeypatch.setattr(server, "TOKENIZER", str(tmp_path / "tokenizer.json"))
    server._state.clear()
    with TestClient(server.app) as c:
        yield c
    server._state.clear()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_models(client):
    r = client.get("/v1/models")
    assert r.status_code == 200
    assert r.json()["data"][0]["id"] == "jagx-nano-2.6m"


def test_completions(client):
    r = client.post("/v1/completions", json={"prompt": "Question: What is 1 + 1?\nAnswer:",
                                             "max_new_tokens": 4, "temperature": 0.0})
    assert r.status_code == 200
    body = r.json()
    assert "text" in body
    assert body["completion_tokens"] <= 4


def test_chat(client):
    r = client.post("/v1/chat", json={"messages": [{"role": "user", "content": "hi"}],
                                      "max_new_tokens": 4})
    assert r.status_code == 200
    assert r.json()["message"]["role"] == "assistant"


def test_index_page(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "JagX AI 2.6" in r.text
