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


def _make_text_pdf(text="JagX Intelligence PDF test"):
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    data = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for number, obj in enumerate(objects, start=1):
        offsets.append(len(data))
        data.extend(f"{number} 0 obj\n".encode("ascii") + obj + b"\nendobj\n")
    xref_offset = len(data)
    data.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    data.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        data.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    data.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode("ascii")
    )
    return bytes(data)


def test_pdf_document_extracts_text_with_page_metadata():
    from jagx.multimodal import load_pdf_document

    doc = load_pdf_document("brief.pdf", _make_text_pdf())
    assert doc.filename == "brief.pdf"
    assert doc.page_count == 1
    assert "JagX Intelligence PDF test" in doc.text


def test_pdf_document_rejects_bad_header_and_wrong_extension():
    from jagx.multimodal import load_pdf_document

    with pytest.raises(ValueError, match="PDF header"):
        load_pdf_document("brief.pdf", b"not a PDF")
    with pytest.raises(ValueError, match="end in .pdf"):
        load_pdf_document("brief.txt", _make_text_pdf())


def test_pdf_document_rejects_scanned_or_empty_text_pdf():
    from jagx.multimodal import load_pdf_document

    blank = _make_text_pdf("")
    with pytest.raises(ValueError, match="no extractable text"):
        load_pdf_document("scan.pdf", blank)


def test_pdf_document_enforces_upload_size_limit():
    from jagx.multimodal import PDFDocument, load_pdf_document

    with pytest.raises(ValueError, match="5 MiB"):
        load_pdf_document("large.pdf", b"%PDF-" + b"x" * PDFDocument.MAX_BYTES)


def test_pdf_ocr_renders_pages_and_transcribes_with_vision_provider():
    import fitz
    from jagx.multimodal.pdf_ocr import ocr_pdf

    pdf = fitz.open()
    page = pdf.new_page(width=300, height=400)
    page.insert_text((40, 80), "SCANNED JAGX TEST")
    raw = pdf.tobytes()
    pdf.close()

    class FakeOCRProvider:
        provider_id = "vision-test"

        def analyze_image(self, data_url, **kwargs):
            assert data_url.startswith("data:image/png;base64,")
            assert "Transcribe all clearly visible text" in kwargs["prompt"]
            return "SCANNED JAGX TEST"

    result = ocr_pdf(raw, FakeOCRProvider(), model="vision-ocr")
    assert result.page_count == 1
    assert result.provider == "vision-test"
    assert "[Page 1]" in result.text
    assert "SCANNED JAGX TEST" in result.text


def test_pdf_ocr_rejects_invalid_and_too_many_pages():
    import fitz
    from jagx.multimodal.pdf_ocr import ocr_pdf

    class FakeOCRProvider:
        provider_id = "vision-test"

        def analyze_image(self, data_url, **kwargs):
            return "text"

    with pytest.raises(ValueError, match="PDF header"):
        ocr_pdf(b"not pdf", FakeOCRProvider(), model="vision-ocr")

    pdf = fitz.open()
    for _ in range(6):
        pdf.new_page()
    raw = pdf.tobytes()
    pdf.close()
    with pytest.raises(ValueError, match="between 1 and 5 pages"):
        ocr_pdf(raw, FakeOCRProvider(), model="vision-ocr")


def test_docx_extraction_reads_paragraphs_and_tables():
    import io
    from docx import Document
    from jagx.multimodal import load_docx_document

    doc = Document()
    doc.add_paragraph("JagX Intelligence project")
    table = doc.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Region"
    table.cell(0, 1).text = "West Africa"
    stream = io.BytesIO()
    doc.save(stream)
    result = load_docx_document("brief.docx", stream.getvalue())
    assert result.kind == "docx"
    assert "JagX Intelligence project" in result.text
    assert "West Africa" in result.text


def test_xlsx_extraction_preserves_formulas_without_evaluating_them():
    import io
    from openpyxl import Workbook
    from jagx.multimodal import load_xlsx_document

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Revenue"
    sheet.append(["Country", "Revenue", "Formula"])
    sheet.append(["Nigeria", 1200, "=B2*2"])
    stream = io.BytesIO()
    workbook.save(stream)
    workbook.close()
    result = load_xlsx_document("metrics.xlsx", stream.getvalue())
    assert result.kind == "xlsx"
    assert "Nigeria" in result.text
    assert "1200" in result.text
    assert "=B2*2" in result.text


def test_office_parsers_reject_wrong_extension_malformed_and_oversized():
    from jagx.multimodal import OfficeDocument, load_docx_document, load_xlsx_document

    with pytest.raises(ValueError, match="end in .docx"):
        load_docx_document("notes.txt", b"not a package")
    with pytest.raises(ValueError, match="malformed"):
        load_xlsx_document("metrics.xlsx", b"not a zip file")
    with pytest.raises(ValueError, match="5 MiB"):
        load_docx_document("large.docx", b"x" * (OfficeDocument.MAX_BYTES + 1))

def test_audio_input_accepts_supported_signatures_and_rejects_mismatch():
    from jagx.multimodal import AudioInput

    wav = AudioInput("voice.wav", b"RIFF0000WAVEaudio", "")
    assert wav.content_type == "audio/wav"
    webm = AudioInput("voice.webm", bytes.fromhex("1a45dfa3") + b"audio", "")
    assert webm.content_type == "audio/webm"
    with pytest.raises(ValueError, match="signature"):
        AudioInput("voice.wav", b"not a wave file", "")
    with pytest.raises(ValueError, match="supported audio formats"):
        AudioInput("voice.exe", b"RIFF0000WAVE", "")
    with pytest.raises(ValueError, match="10 MiB"):
        AudioInput("large.wav", b"RIFF0000WAVE" + b"x" * (10 * 1024 * 1024), "")
