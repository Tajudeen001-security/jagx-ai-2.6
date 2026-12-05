from datetime import datetime, timezone

import httpx
import pytest

from jagx.multimodal import ImageInput
from jagx.multimodal.camera import CameraFrame
from jagx.web import SearchResult, SerperSearchProvider, WebResearchService


def test_camera_frame_requires_explicit_consent_and_valid_metadata():
    image = ImageInput("image/jpeg", bytes([255, 216, 255]) + b"frame")
    with pytest.raises(PermissionError):
        CameraFrame(image, datetime.now(timezone.utc), 0, False)
    frame = CameraFrame(image, datetime.now(timezone.utc), 1, True)
    assert frame.sequence == 1


def test_camera_frame_requires_timezone_and_nonnegative_sequence():
    image = ImageInput("image/jpeg", bytes([255, 216, 255]) + b"frame")
    with pytest.raises(ValueError):
        CameraFrame(image, datetime.now(), 0, True)
    with pytest.raises(ValueError):
        CameraFrame(image, datetime.now(timezone.utc), -1, True)


def test_web_research_preserves_sources_and_limits_results():
    class FakeSearch:
        provider_id = "fake"

        def search(self, query, *, limit):
            return [
                SearchResult("JagX", "https://example.org/jagx", "JagX project", "fixture"),
                SearchResult("Africa", "https://example.org/africa", "African knowledge", "fixture"),
            ]

    result = WebResearchService(FakeSearch()).search("JagX Intelligence", limit=1)
    assert result.provider == "fake"
    assert result.query == "JagX Intelligence"
    assert len(result.results) == 1
    assert result.results[0].url == "https://example.org/jagx"


def test_search_result_rejects_insecure_or_invalid_urls():
    with pytest.raises(ValueError):
        SearchResult("bad", "http://example.org", "snippet", "test")


def test_web_search_query_and_limit_validation():
    service = WebResearchService(object())
    with pytest.raises(ValueError):
        service.search(" ")
    with pytest.raises(ValueError):
        service.search("query", limit=11)


def test_serper_adapter_sends_key_server_side_and_normalizes_sources():
    def handler(request):
        assert request.url.host == "google.serper.dev"
        assert request.headers["X-API-KEY"] == "test-secret"
        assert request.read()
        return httpx.Response(200, json={"organic": [{
            "title": "A source", "link": "https://example.org/page", "snippet": "A useful result"
        }]})

    provider = SerperSearchProvider("test-secret", transport=httpx.MockTransport(handler))
    results = provider.search("African history", limit=3)
    assert results[0].title == "A source"
    assert results[0].source == "Serper web search"


def test_serper_adapter_sanitizes_provider_errors():
    def handler(request):
        return httpx.Response(503, text="secret provider details")

    provider = SerperSearchProvider("test-secret", transport=httpx.MockTransport(handler))
    with pytest.raises(RuntimeError, match="request failed"):
        provider.search("query")
