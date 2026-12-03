"""Validated image and text-document inputs; no arbitrary URL fetching."""
from __future__ import annotations

import base64
import binascii
import io
from dataclasses import dataclass
from pathlib import PurePath


@dataclass(frozen=True)
class ImageInput:
    mime_type: str
    data: bytes

    MAX_BYTES = 5 * 1024 * 1024
    ALLOWED_MIME_TYPES = {"image/jpeg", "image/png", "image/webp"}

    def __post_init__(self) -> None:
        if self.mime_type not in self.ALLOWED_MIME_TYPES:
            raise ValueError("image MIME type must be JPEG, PNG, or WebP")
        if not isinstance(self.data, bytes) or not self.data:
            raise ValueError("image data must be non-empty bytes")
        signatures = {
            "image/jpeg": self.data.startswith(bytes([255, 216, 255])),
            "image/png": self.data.startswith(bytes([137, 80, 78, 71, 13, 10, 26, 10])),
            "image/webp": len(self.data) >= 12 and self.data.startswith(b"RIFF") and self.data[8:12] == b"WEBP",
        }
        if not signatures[self.mime_type]:
            raise ValueError("image bytes do not match the declared MIME type")
        if len(self.data) > self.MAX_BYTES:
            raise ValueError("image exceeds the 5 MiB limit")

    @classmethod
    def from_data_url(cls, value: str) -> "ImageInput":
        if not isinstance(value, str) or len(value) > (cls.MAX_BYTES * 4 // 3 + 256):
            raise ValueError("image data URL is invalid or too large")
        header, separator, encoded = value.partition(",")
        if not separator or not header.startswith("data:") or not header.endswith(";base64"):
            raise ValueError("image must be supplied as a base64 data URL")
        mime_type = header[5:-7]
        if mime_type not in cls.ALLOWED_MIME_TYPES:
            raise ValueError("image MIME type must be JPEG, PNG, or WebP")
        try:
            data = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("image data URL contains invalid base64") from exc
        return cls(mime_type=mime_type, data=data)

    def to_data_url(self) -> str:
        encoded = base64.b64encode(self.data).decode("ascii")
        return f"data:{self.mime_type};base64,{encoded}"


@dataclass(frozen=True)
class TextDocument:
    filename: str
    text: str

    MAX_BYTES = 1 * 1024 * 1024
    ALLOWED_EXTENSIONS = {".txt", ".md", ".csv", ".json"}

    def __post_init__(self) -> None:
        suffix = PurePath(self.filename).suffix.lower()
        if suffix not in self.ALLOWED_EXTENSIONS:
            raise ValueError("supported text documents: TXT, MD, CSV, JSON")
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("document text must be non-empty")
        if len(self.text.encode("utf-8")) > self.MAX_BYTES:
            raise ValueError("document exceeds the 1 MiB limit")


def load_text_document(filename: str, content: bytes) -> TextDocument:
    """Decode bounded UTF-8 text; never opens a filesystem path."""
    if not isinstance(content, bytes) or not content:
        raise ValueError("document content must be non-empty bytes")
    if len(content) > TextDocument.MAX_BYTES:
        raise ValueError("document exceeds the 1 MiB limit")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("document must use UTF-8 encoding") from exc
    return TextDocument(filename=filename, text=text)


@dataclass(frozen=True)
class PDFDocument:
    """Text extracted from a bounded, text-based PDF document."""

    filename: str
    text: str
    page_count: int

    MAX_BYTES = 5 * 1024 * 1024
    MAX_PAGES = 20
    MAX_CHARS = 16_000

    def __post_init__(self) -> None:
        if PurePath(self.filename).suffix.lower() != ".pdf":
            raise ValueError("PDF filename must end in .pdf")
        if not self.text.strip():
            raise ValueError("PDF contains no extractable text; scanned PDFs are not supported yet")
        if len(self.text) > self.MAX_CHARS:
            raise ValueError("PDF extracted text exceeds the 16,000 character limit")
        if not 1 <= self.page_count <= self.MAX_PAGES:
            raise ValueError("PDF must contain between 1 and 20 pages")


def load_pdf_document(filename: str, content: bytes) -> PDFDocument:
    """Extract text from a small PDF without writing it to disk or fetching URLs."""
    if PurePath(filename).suffix.lower() != ".pdf":
        raise ValueError("PDF filename must end in .pdf")
    if not isinstance(content, bytes) or not content:
        raise ValueError("PDF content must be non-empty bytes")
    if len(content) > PDFDocument.MAX_BYTES:
        raise ValueError("PDF exceeds the 5 MiB upload limit")
    if not content.startswith(b"%PDF-"):
        raise ValueError("file does not have a valid PDF header")

    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(content), strict=True)
        if reader.is_encrypted:
            raise ValueError("encrypted PDFs are not supported")
        page_count = len(reader.pages)
        if not 1 <= page_count <= PDFDocument.MAX_PAGES:
            raise ValueError("PDF must contain between 1 and 20 pages")
        extracted = []
        total_chars = 0
        for page in reader.pages:
            page_text = page.extract_text() or ""
            total_chars += len(page_text)
            if total_chars > PDFDocument.MAX_CHARS:
                raise ValueError("PDF extracted text exceeds the 16,000 character limit")
            if page_text.strip():
                extracted.append(page_text)
        text = "\n\n".join(extracted).strip()
        return PDFDocument(filename=filename, text=text, page_count=page_count)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("PDF could not be parsed safely") from exc
