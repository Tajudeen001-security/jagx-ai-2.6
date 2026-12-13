import base64
import io

import pytest

from jagx.multimodal import ImageInput, load_text_document, load_pdf_document


def _make_text_pdf(text="JagX native document test"):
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
    data.extend(f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode("ascii"))
    return bytes(data)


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
def test_image_rejects_remote_unsupported_and_invalid_data_urls(value):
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


def test_pdf_document_extracts_text_with_page_metadata():
    doc = load_pdf_document("brief.pdf", _make_text_pdf())
    assert doc.filename == "brief.pdf"
    assert doc.page_count == 1
    assert "JagX native document test" in doc.text


def test_pdf_document_rejects_bad_header_and_wrong_extension():
    with pytest.raises(ValueError, match="PDF header"):
        load_pdf_document("brief.pdf", b"not a PDF")
    with pytest.raises(ValueError, match="end in .pdf"):
        load_pdf_document("brief.txt", _make_text_pdf())


def test_pdf_document_rejects_empty_text_pdf():
    with pytest.raises(ValueError, match="no extractable text"):
        load_pdf_document("scan.pdf", _make_text_pdf(""))


def test_docx_extraction_reads_paragraphs_and_tables():
    from docx import Document
    from jagx.multimodal import load_docx_document

    document = Document()
    document.add_paragraph("JagX Native Foundation")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Region"
    table.cell(0, 1).text = "West Africa"
    stream = io.BytesIO()
    document.save(stream)
    result = load_docx_document("brief.docx", stream.getvalue())
    assert result.kind == "docx"
    assert "JagX Native Foundation" in result.text
    assert "West Africa" in result.text


def test_xlsx_extraction_does_not_evaluate_formulas():
    from openpyxl import Workbook
    from jagx.multimodal import load_xlsx_document

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Revenue"
    sheet.append(["Country", "Revenue", "Formula"])
    sheet.append(["Nigeria", 100, "=B2*2"])
    stream = io.BytesIO()
    workbook.save(stream)
    result = load_xlsx_document("finance.xlsx", stream.getvalue())
    assert result.kind == "xlsx"
    assert "Nigeria" in result.text
    assert "=B2*2" in result.text
