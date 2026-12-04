import httpx
import pytest

from jagx.providers import ChatMessage, ProviderError, ProviderRegistry
from jagx.providers.openai_compatible import OpenAICompatibleProvider


def test_chat_message_validates_role_and_content():
    assert ChatMessage("user", "Hello").content == "Hello"
    with pytest.raises(ValueError):
        ChatMessage("tool", "not allowed")
    with pytest.raises(ValueError):
        ChatMessage("user", "  ")


def test_registry_registers_and_resolves_explicitly():
    provider = OpenAICompatibleProvider(
        base_url="http://localhost:9000/v1",
        api_key="test-key",
    )
    registry = ProviderRegistry()
    registry.register(provider)
    assert registry.get("openai-compatible") is provider
    assert registry.list_ids() == ["openai-compatible"]
    with pytest.raises(ValueError):
        registry.register(provider)
    with pytest.raises(ProviderError):
        registry.get("missing")


def test_openai_compatible_adapter_maps_request_and_response():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["authorization"] = request.headers["Authorization"]
        seen["payload"] = request.read().decode()
        return httpx.Response(200, json={
            "model": "test-model",
            "choices": [{
                "message": {"role": "assistant", "content": "Hello from JagX gateway"},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 4, "completion_tokens": 5},
        })

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = OpenAICompatibleProvider(
        base_url="https://provider.example/v1",
        api_key="secret-test-token",
        client=client,
    )
    result = provider.chat(
        [ChatMessage("user", "Hello")],
        model="test-model",
        max_tokens=32,
        temperature=0.1,
    )

    assert result.text == "Hello from JagX gateway"
    assert result.prompt_tokens == 4
    assert result.completion_tokens == 5
    assert seen["url"] == "https://provider.example/v1/chat/completions"
    assert seen["authorization"] == "Bearer secret-test-token"
    assert '"max_tokens":32' in seen["payload"]
    client.close()


def test_adapter_rejects_insecure_remote_endpoint():
    with pytest.raises(ValueError):
        OpenAICompatibleProvider(
            base_url="http://provider.example/v1",
            api_key="test-key",
        )


def test_adapter_requires_key_and_bounds_generation():
    with pytest.raises(ValueError):
        OpenAICompatibleProvider(
            base_url="https://provider.example/v1",
            api_key="",
        )

    provider = OpenAICompatibleProvider(
        base_url="https://provider.example/v1",
        api_key="test-key",
        client=httpx.Client(transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={
                "choices": [{"message": {"content": "ok"}}]
            })
        )),
    )
    with pytest.raises(ValueError):
        provider.chat([ChatMessage("user", "Hi")], model="m", max_tokens=99999)


def test_openai_compatible_adapter_maps_image_request():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        import json
        seen["payload"] = json.loads(request.read())
        return httpx.Response(200, json={
            "model": "vision-test",
            "choices": [{
                "message": {"role": "assistant", "content": "A blue circle."},
                "finish_reason": "stop",
            }],
        })

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = OpenAICompatibleProvider(
        base_url="https://vision.example/v1",
        api_key="vision-secret",
        client=client,
    )
    result = provider.analyze_image(
        "data:image/png;base64,cGl4ZWxz",
        prompt="Describe this image.",
        model="vision-test",
        max_tokens=48,
    )
    assert result == "A blue circle."
    parts = seen["payload"]["messages"][0]["content"]
    assert parts[0] == {"type": "text", "text": "Describe this image."}
    assert parts[1]["type"] == "image_url"
    assert parts[1]["image_url"]["url"] == "data:image/png;base64,cGl4ZWxz"
    assert seen["payload"]["max_tokens"] == 48
    client.close()


def test_openai_compatible_adapter_rejects_unsupported_image_url():
    provider = OpenAICompatibleProvider(
        base_url="https://vision.example/v1",
        api_key="vision-secret",
        client=httpx.Client(transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"choices": []})
        )),
    )
    with pytest.raises(ValueError):
        provider.analyze_image(
            "https://example.com/image.png",
            prompt="Describe it",
            model="vision-test",
        )

def test_audio_transcription_uses_configured_provider_and_returns_text():
    from jagx.multimodal.audio import AudioInput, transcribe_audio

    seen = {}
    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("Authorization")
        body = request.read()
        seen["multipart"] = body
        return httpx.Response(200, json={"text": "Hello from Lagos."})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    audio = AudioInput("voice.wav", b"RIFF" + b"\x00\x00\x00\x00" + b"WAVE" + b"audio", "")
    text = transcribe_audio(
        audio, base_url="https://speech.example/v1", api_key="speech-secret",
        model="whisper-test", language="en", client=client,
    )
    assert text == "Hello from Lagos."
    assert seen["url"] == "https://speech.example/v1/audio/transcriptions"
    assert seen["auth"] == "Bearer speech-secret"
    assert b'name="model"' in seen["multipart"]
    assert b"whisper-test" in seen["multipart"]
    assert b"voice.wav" in seen["multipart"]
    client.close()


def test_audio_transcription_rejects_invalid_language_and_empty_provider_response():
    from jagx.multimodal.audio import AudioInput, transcribe_audio
    audio = AudioInput("voice.wav", b"RIFF0000WAVEaudio", "")
    with pytest.raises(ValueError, match="language"):
        transcribe_audio(audio, base_url="https://speech.example/v1", api_key="x",
                         model="speech", language="english language")
    client = httpx.Client(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json={"text": " "})
    ))
    with pytest.raises(ProviderError):
        transcribe_audio(audio, base_url="https://speech.example/v1", api_key="x",
                         model="speech", client=client)
    client.close()


def test_audio_transcription_rejects_insecure_remote_provider_url():
    from jagx.multimodal.audio import AudioInput, transcribe_audio
    audio = AudioInput("voice.wav", b"RIFF0000WAVEaudio", "")
    with pytest.raises(ValueError, match="HTTPS"):
        transcribe_audio(
            audio, base_url="http://provider.example/v1",
            api_key="secret", model="speech-model",
        )
