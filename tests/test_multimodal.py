import base64

import pytest

from jagx.multimodal import ImageInput, load_text_document
from jagx.multimodal.vision import analyze_image
from jagx.providers import ProviderError


def test_image_data_url_round_trip():
    raw = bytes([137, 80, 78, 71, 13, 10, 26, 10]) + b"small-image-fixture"
    encoded = base64.b64encode(raw).decode("ascii")
    image = ImageInput.from_data_url(f"data:image/png;base64,{encoded}")
    assert image.data == raw
    assert image.to_data_url() == f"data:image/png;base64,{encoded}"


@pytest.mark.parametrize("value", [
    "https://example.com/image.png",
    "data:image/svg+xml;base64,PHN2Zz4=",
    "data:image/png,not-base64",
    "data:image/png;base64,not valid!",
])
def test_image_rejects_remote_urls_unsupported_types_and_invalid_base64(value):
    with pytest.raises(ValueError):
        ImageInput.from_data_url(value)


def test_image_rejects_empty_or_oversized_bytes():
    with pytest.raises(ValueError):
        ImageInput("image/png", b"")
    with pytest.raises(ValueError):
        ImageInput("image/png", bytes([137, 80, 78, 71, 13, 10, 26, 10]) + b"x" * (ImageInput.MAX_BYTES + 1))


def test_text_document_utf8_and_extension_validation():
    doc = load_text_document("notes.md", b"# JagX\nHello")
    assert doc.text == "# JagX\nHello"
    with pytest.raises(ValueError):
        load_text_document("notes.pdf", b"%PDF")
    with pytest.raises(ValueError):
        load_text_document("notes.txt", b"\xff")


def test_text_document_size_limit():
    with pytest.raises(ValueError):
        load_text_document("large.txt", b"x" * (1_048_576 + 1))


def test_vision_wrapper_validates_inputs_and_maps_result():
    class FakeVisionProvider:
        provider_id = "vision-test"

        def analyze_image(self, data_url, **kwargs):
            assert data_url.startswith("data:image/png;base64,")
            assert kwargs["model"] == "vision-model"
            return "A red square."

    image = ImageInput("image/png", bytes([137, 80, 78, 71, 13, 10, 26, 10]) + b"pixels")
    result = analyze_image(FakeVisionProvider(), image, model="vision-model")
    assert result.text == "A red square."
    assert result.provider == "vision-test"


def test_vision_wrapper_rejects_empty_response():
    class EmptyVisionProvider:
        provider_id = "vision-test"

        def analyze_image(self, data_url, **kwargs):
            return " "

    with pytest.raises(ProviderError):
        analyze_image(EmptyVisionProvider(), ImageInput("image/png", bytes([137, 80, 78, 71, 13, 10, 26, 10]) + b"x"), model="vision-model")


def test_image_text_extraction_uses_transcription_instruction():
    from jagx.multimodal.ocr import extract_image_text

    class FakeVisionProvider:
        provider_id = "ocr-test"

        def analyze_image(self, data_url, **kwargs):
            assert "Transcribe all clearly visible text" in kwargs["prompt"]
            assert kwargs["temperature"] == 0.0
            return "WELCOME TO LAGOS"

    result = extract_image_text(
        FakeVisionProvider(), ImageInput("image/jpeg", bytes([255, 216, 255]) + b"image-bytes"), model="ocr-model"
    )
    assert result.text == "WELCOME TO LAGOS"
    assert result.provider == "ocr-test"


def test_image_rejects_mismatched_mime_signature():
    with pytest.raises(ValueError, match="do not match"):
        ImageInput("image/png", b"not-really-a-png")
