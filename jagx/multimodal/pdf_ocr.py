"""Render bounded PDF pages and transcribe them with the configured vision model."""
from __future__ import annotations

from dataclasses import dataclass

from jagx.providers.openai_compatible import OpenAICompatibleProvider

from .contracts import ImageInput
from .ocr import extract_image_text


@dataclass(frozen=True)
class PDFOCRResult:
    provider: str
    model: str
    page_count: int
    text: str


def ocr_pdf(
    content: bytes,
    provider: OpenAICompatibleProvider,
    *,
    model: str,
    max_pages: int = 5,
    max_tokens_per_page: int = 1024,
) -> PDFOCRResult:
    """Render at most five PDF pages to bounded PNGs and OCR each page.

    No filesystem writes, remote URLs, or arbitrary paths are accepted.
    """
    if not isinstance(content, bytes) or not content:
        raise ValueError("PDF content must be non-empty bytes")
    if len(content) > 5 * 1024 * 1024:
        raise ValueError("PDF exceeds the 5 MiB upload limit")
    if not content.startswith(b"%PDF-"):
        raise ValueError("file does not have a valid PDF header")
    if not 1 <= max_pages <= 5:
        raise ValueError("PDF OCR page limit must be between 1 and 5")
    if not 1 <= max_tokens_per_page <= 2048:
        raise ValueError("max_tokens_per_page must be between 1 and 2048")

    document = None
    try:
        import fitz

        document = fitz.open(stream=content, filetype="pdf")
        if document.needs_pass:
            raise ValueError("encrypted PDFs are not supported")
        count = len(document)
        if not 1 <= count <= max_pages:
            raise ValueError("PDF OCR supports between 1 and 5 pages per request")
        page_texts = []
        provider_id = getattr(provider, "provider_id", "vision-provider")
        for index in range(count):
            page = document.load_page(index)
            rect = page.rect
            if rect.width <= 0 or rect.height <= 0:
                raise ValueError("PDF contains a page with invalid dimensions")
            scale = min(1.5, 1600 / max(rect.width, rect.height))
            pixmap = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
            png = pixmap.tobytes("png")
            image = ImageInput("image/png", png)
            result = extract_image_text(
                provider, image, model=model, max_tokens=max_tokens_per_page
            )
            page_texts.append(f"[Page {index + 1}]\\n{result.text}")
        return PDFOCRResult(
            provider=provider_id,
            model=model,
            page_count=count,
            text="\\n\\n".join(page_texts),
        )
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("PDF could not be rendered or processed for OCR") from exc
    finally:
        if document is not None:
            document.close()
