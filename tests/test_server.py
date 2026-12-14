"""Native-only FastAPI tests; no external AI provider or network is used."""
import base64

import pytest
import torch
from fastapi.testclient import TestClient

from jagx.config import ModelConfig
from jagx.model import JagXModel
from jagx.tokenizer import BPETokenizer


@pytest.fixture()
def client(tmp_path, monkeypatch):
    from jagx import server

    corpus = ["Question: What is 1 + 1?\nAnswer: 2"] * 50
    tokenizer = BPETokenizer.train(corpus, vocab_size=300)
    tokenizer.save(tmp_path / "tokenizer.json")
    config = ModelConfig(vocab_size=tokenizer.vocab_size, d_model=32, n_layers=2,
                         n_heads=4, d_ff=64, max_seq_len=32)
    model = JagXModel(config)
    torch.save({"model": model.state_dict(), "model_config": config.to_dict(), "step": 0},
               tmp_path / "checkpoint.pt")
    monkeypatch.setattr(server, "CHECKPOINT", str(tmp_path / "checkpoint.pt"))
    monkeypatch.setattr(server, "TOKENIZER", str(tmp_path / "tokenizer.json"))
    server._state.clear()
    with TestClient(server.app) as test_client:
        yield test_client
    server._state.clear()


def test_health_reports_native_model_without_fallback(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["provider_fallback"] is False
    assert body["params"] > 0


def test_models_reports_loaded_jagx_checkpoint(client):
    response = client.get("/v1/models")
    assert response.status_code == 200
    body = response.json()["data"][0]
    assert body["id"] == "jagx-native-development"
    assert body["owned_by"] == "JagX / JRILICENSE"
    assert body["provider_fallback"] is False


def test_completions_use_local_checkpoint(client):
    response = client.post("/v1/completions", json={
        "prompt": "Question: What is 1 + 1?\nAnswer:",
        "max_new_tokens": 4, "temperature": 0.0,
    })
    assert response.status_code == 200
    assert response.json()["completion_tokens"] <= 4


def test_chat_uses_local_checkpoint(client):
    response = client.post("/v1/chat", json={
        "messages": [{"role": "user", "content": "Hello JagX"}],
        "max_new_tokens": 4,
    })
    assert response.status_code == 200
    assert response.json()["message"]["role"] == "assistant"


def test_chat_preserves_system_and_assistant_roles(client, monkeypatch):
    from jagx import server

    captured = {}

    def capture(prompt, max_new_tokens, temperature, top_k):
        captured["prompt"] = prompt
        return {"text": "Ready.", "prompt_tokens": 1, "completion_tokens": 1,
                "finish_reason": "stop"}

    monkeypatch.setattr(server, "_complete", capture)
    response = client.post("/v1/chat", json={
        "messages": [
            {"role": "system", "content": "Follow the user's requested format."},
            {"role": "user", "content": "Give me a short greeting."},
            {"role": "assistant", "content": "Previous response."},
            {"role": "user", "content": "Now continue."},
        ],
        "max_new_tokens": 4,
    })

    assert response.status_code == 200
    assert captured["prompt"] == (
        "System instructions: Follow the user's requested format.\n"
        "Question: Give me a short greeting.\n"
        "Answer: Previous response.\n"
        "Question: Now continue.\n"
        "Answer: "
    )


def test_index_is_native_only(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "No hosted AI fallback" in response.text
    assert "apiKey" not in response.text
    assert "OpenAI" not in response.text


def test_intelligence_api_requires_jagx_application_access_key(client, monkeypatch):
    monkeypatch.delenv("JAGX_API_ACCESS_KEY", raising=False)
    monkeypatch.delenv("JAGX_API_KEYS", raising=False)
    response = client.post("/v1/intelligence/chat", json={"prompt": "Explain AI"})
    assert response.status_code == 503


def test_intelligence_api_rejects_invalid_jagx_key(client, monkeypatch):
    monkeypatch.setenv("JAGX_API_ACCESS_KEY", "correct-secret")
    response = client.post(
        "/v1/intelligence/chat",
        headers={"X-JagX-API-Key": "wrong-secret"},
        json={"prompt": "Explain AI"},
    )
    assert response.status_code == 401


def test_intelligence_api_authenticates_its_own_application_key(client, monkeypatch):
    monkeypatch.setenv("JAGX_API_ACCESS_KEY", "correct-secret")
    response = client.get("/v1/intelligence/me", headers={"X-JagX-API-Key": "correct-secret"})
    assert response.status_code == 200
    assert response.json() == {"authenticated": True, "user_id": "legacy-shared"}


def test_intelligence_chat_rejects_web_model_fallback(client, monkeypatch):
    monkeypatch.setenv("JAGX_API_ACCESS_KEY", "correct-secret")
    response = client.post(
        "/v1/intelligence/chat",
        headers={"X-JagX-API-Key": "correct-secret"},
        json={"prompt": "Search the web", "use_web": True},
    )
    assert response.status_code == 501
    assert "External search" in response.json()["detail"]


def test_native_document_analysis_uses_local_model(client, monkeypatch):
    monkeypatch.setenv("JAGX_API_ACCESS_KEY", "correct-secret")
    response = client.post(
        "/v1/intelligence/document",
        headers={"X-JagX-API-Key": "correct-secret"},
        json={"filename": "notes.txt", "content": "JagX native foundation notes"},
    )
    assert response.status_code == 200
    assert response.json()["filename"] == "notes.txt"
    assert "text" in response.json()


def test_vision_and_audio_are_explicitly_disabled_until_native_weights_exist(client, monkeypatch):
    monkeypatch.setenv("JAGX_API_ACCESS_KEY", "correct-secret")
    image = "data:image/png;base64," + base64.b64encode(b"not-a-real-png").decode()
    vision = client.post(
        "/v1/intelligence/vision",
        headers={"X-JagX-API-Key": "correct-secret"},
        json={"image_data_url": image},
    )
    audio = client.post(
        "/v1/intelligence/audio/transcriptions",
        headers={"X-JagX-API-Key": "correct-secret"},
        json={"filename": "clip.wav", "audio_base64": "UklGRg=="},
    )
    assert vision.status_code == 501
    assert audio.status_code == 501
    assert "External AI providers" in vision.json()["detail"]
    assert "External AI providers" in audio.json()["detail"]


def test_per_user_jagx_api_key_authentication(client, monkeypatch):
    monkeypatch.setenv("JAGX_API_KEYS", '{"user_alpha":"' + "a" * 40 + '"}')
    monkeypatch.delenv("JAGX_API_ACCESS_KEY", raising=False)
    response = client.get("/v1/intelligence/me", headers={"X-JagX-API-Key": "a" * 40})
    assert response.status_code == 200
    assert response.json() == {"authenticated": True, "user_id": "user_alpha"}


def test_external_model_environment_variables_are_ignored(client, monkeypatch):
    import importlib.util

    monkeypatch.setenv("JAGX_API_ACCESS_KEY", "jagx-application-secret")
    monkeypatch.setenv("JAGX_PROVIDER_BASE_URL", "https://external-model.invalid/v1")
    monkeypatch.setenv("JAGX_PROVIDER_API_KEY", "external-secret-must-never-be-read")
    monkeypatch.setenv("JAGX_PROVIDER_MODEL", "external-model")
    assert importlib.util.find_spec("jagx.providers") is None

    response = client.post(
        "/v1/intelligence/chat",
        headers={"X-JagX-API-Key": "jagx-application-secret"},
        json={"prompt": "Answer using the native JagX checkpoint.", "max_tokens": 4},
    )
    assert response.status_code == 200
    assert response.json()["provider_fallback"] is False
    assert "provider" not in response.json()
