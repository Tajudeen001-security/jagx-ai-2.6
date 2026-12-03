"""Bounded OCR-style transcription using an explicitly configured vision model."""
from __future__ import annotations

from dataclasses import dataclass

from jagx.providers.openai_compatible import OpenAICompatibleProvider

from .contracts import ImageInput
from .vision import analyze_image


@dataclass(frozen=True)
class OCRResult:
    provider: str
    model: str
    text: str


def extract_image_text(
    provider: OpenAICompatibleProvider,
    image: ImageInput,
    *,
    model: str,
    max_tokens: int = 1024,
) -> OCRResult:
    """Ask a vision model to transcribe visible text without inventing missing words."""
    result = analyze_image(
        provider,
        image,
        model=model,
        prompt=(
            "Transcribe all clearly visible text in reading order. Preserve line breaks "
            "where useful. Mark unreadable portions as [unclear]. Do not infer or invent "
            "text that is not visibly present."
        ),
        max_tokens=max_tokens,
        temperature=0.0,
    )
    return OCRResult(provider=result.provider, model=result.model, text=result.text)
