"""Native input contracts and local document parsers; no hosted AI adapters."""
from .contracts import ImageInput, TextDocument, PDFDocument, load_text_document, load_pdf_document
from .camera import CameraFrame
from .office import OfficeDocument, load_docx_document, load_xlsx_document

__all__ = [
    "ImageInput", "TextDocument", "PDFDocument", "load_text_document",
    "load_pdf_document", "CameraFrame", "OfficeDocument",
    "load_docx_document", "load_xlsx_document",
]
