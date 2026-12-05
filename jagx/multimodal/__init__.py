from .audio import AudioInput, transcribe_audio
"""Bounded multimodal input contracts for JagX Intelligence."""
from .contracts import ImageInput, TextDocument, PDFDocument, load_text_document, load_pdf_document
from .vision import VisionResult, analyze_image
from .ocr import OCRResult, extract_image_text
from .pdf_ocr import PDFOCRResult, ocr_pdf
from .camera import CameraFrame
from .office import OfficeDocument, load_docx_document, load_xlsx_document

__all__ = [
    "ImageInput", "TextDocument", "PDFDocument", "load_text_document", "load_pdf_document",
    "VisionResult", "analyze_image", "OCRResult", "extract_image_text",
    "PDFOCRResult", "ocr_pdf", "CameraFrame", "OfficeDocument", "load_docx_document", "load_xlsx_document", "AudioInput", "transcribe_audio",
]
