import httpx
import pytest

from jagx.providers.base import ProviderError
from jagx.multimodal.speech import synthesize_speech


def test_speech_adapter_sends_authenticated_request_and_returns_bounded_audio():
    seen = {}
    def handler(request):
        import json
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("Authorization")
        seen["payload"] = json.loads(request.read())
        return httpx.Response(200, content=b"ID3" + b"\x00" * 32)
    client = httpx.Client(transport=httpx.MockTransport(handler))
    audio, mime = synthesize_speech(
        "Hello from JagX.", base_url="https://speech.example/v1",
        api_key="server-secret", model="tts-test", voice="alloy",
        response_format="mp3", client=client,
    )
    assert audio.startswith(b"ID3")
    assert mime == "audio/mpeg"
    assert seen["url"] == "https://speech.example/v1/audio/speech"
    assert seen["auth"] == "Bearer server-secret"
    assert seen["payload"] == {
        "model": "tts-test", "input": "Hello from JagX.",
        "voice": "alloy", "response_format": "mp3",
    }
    client.close()


def test_speech_adapter_rejects_invalid_inputs_and_provider_audio():
    with pytest.raises(ValueError, match="1–4,000"):
        synthesize_speech(" ", base_url="https://speech.example/v1",
                          api_key="secret", model="tts")
    with pytest.raises(ValueError, match="supported speech formats"):
        synthesize_speech("hello", base_url="https://speech.example/v1",
                          api_key="secret", model="tts", response_format="exe")
    client = httpx.Client(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, content=b"not-mp3")
    ))
    with pytest.raises(ProviderError):
        synthesize_speech("hello", base_url="https://speech.example/v1",
                          api_key="secret", model="tts", client=client)
    client.close()


def test_speech_adapter_rejects_remote_http_and_oversized_response():
    with pytest.raises(ValueError, match="HTTPS"):
        synthesize_speech("hello", base_url="http://speech.example/v1",
                          api_key="secret", model="tts")
    client = httpx.Client(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, content=b"ID3" + b"x" * (10 * 1024 * 1024))
    ))
    with pytest.raises(ProviderError):
        synthesize_speech("hello", base_url="https://speech.example/v1",
                          api_key="secret", model="tts", client=client)
    client.close()
