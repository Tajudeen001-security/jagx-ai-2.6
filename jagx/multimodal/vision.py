"""Single-image understanding through an explicitly configured vision provider."""
from __future__ import annotations

from dataclasses import dataclass

from jagx.providers import ProviderError
from jagx.providers.openai_compatible import OpenAICompatibleProvider

from .contracts import ImageInput


@dataclass(frozen=True)
class VisionResult:
    provider: str
    model: str
    text: str


def analyze_image(
    provider: OpenAICompatibleProvider,
    image: ImageInput,
    *,
    model: str,
    prompt: str = "Describe the image accurately. Separate visible facts from uncertainty.",
    max_tokens: int = 512,
    temperature: float = 0.2,
) -> VisionResult:
    """Send one validated image to a configured compatible vision endpoint."""
    if not isinstance(image, ImageInput):
        raise TypeError("image must be an ImageInput")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 4000:
        raise ValueError("prompt must contain 1 to 4000 characters")
    if not 1 <= max_tokens <= 2048:
        raise ValueError("max_tokens must be between 1 and 2048")
    if not 0 <= temperature <= 2:
        raise ValueError("temperature must be between 0 and 2")
    if not hasattr(provider, "analyze_image"):
        raise TypeError("provider does not support image understanding")
    text = provider.analyze_image(
        image.to_data_url(), prompt=prompt, model=model,
        max_tokens=max_tokens, temperature=temperature,
    )
    if not isinstance(text, str) or not text.strip():
        raise ProviderError("vision provider returned an empty response")
    return VisionResult(provider=provider.provider_id, model=model, text=text)
