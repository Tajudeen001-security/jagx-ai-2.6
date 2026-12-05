"""Bounded in-memory DOCX and XLSX extraction for document analysis."""
from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from pathlib import PurePath


@dataclass(frozen=True)
class OfficeDocument:
    filename: str
    text: str
    kind: str
    item_count: int

    MAX_BYTES = 5 * 1024 * 1024
    MAX_CHARS = 16_000
    MAX_ZIP_ENTRIES = 2_000
    MAX_UNCOMPRESSED_BYTES = 30 * 1024 * 1024
    MAX_SHEETS = 20
    MAX_ROWS_PER_SHEET = 2_000
    MAX_COLUMNS_PER_SHEET = 50
    MAX_CELLS = 20_000

    def __post_init__(self) -> None:
        if not self.text.strip():
            raise ValueError("Office document contains no extractable text")
        if len(self.text) > self.MAX_CHARS:
            raise ValueError("Office document extracted text exceeds the 16,000 character limit")


def _validate_package(filename: str, content: bytes, extension: str) -> None:
    if PurePath(filename).suffix.lower() != extension:
        raise ValueError(f"filename must end in {extension}")
    if not isinstance(content, bytes) or not content:
        raise ValueError("document content must be non-empty bytes")
    if len(content) > OfficeDocument.MAX_BYTES:
        raise ValueError("Office document exceeds the 5 MiB upload limit")
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            entries = archive.infolist()
            if len(entries) > OfficeDocument.MAX_ZIP_ENTRIES:
                raise ValueError("Office document contains too many package entries")
            expanded = sum(item.file_size for item in entries)
            if expanded > OfficeDocument.MAX_UNCOMPRESSED_BYTES:
                raise ValueError("Office document expands beyond the safe 30 MiB limit")
            if any(item.flag_bits & 0x1 for item in entries):
                raise ValueError("encrypted Office documents are not supported")
            names = {item.filename for item in entries}
            if extension == ".docx" and "[Content_Types].xml" not in names:
                raise ValueError("file is not a valid DOCX package")
            if extension == ".xlsx" and "[Content_Types].xml" not in names:
                raise ValueError("file is not a valid XLSX package")
    except (zipfile.BadZipFile, OSError) as exc:
        raise ValueError("Office document package is malformed") from exc


def load_docx_document(filename: str, content: bytes) -> OfficeDocument:
    """Extract paragraphs and tables; macros and external links are not executed."""
    _validate_package(filename, content, ".docx")
    try:
        from docx import Document

        document = Document(io.BytesIO(content))
        parts: list[str] = []
        for paragraph in document.paragraphs:
            value = paragraph.text.strip()
            if value:
                parts.append(value)
                if sum(map(len, parts)) > OfficeDocument.MAX_CHARS:
                    raise ValueError("Office document extracted text exceeds the 16,000 character limit")
        for table_index, table in enumerate(document.tables, start=1):
            parts.append(f"[Table {table_index}]")
            for row in table.rows:
                cells = [cell.text.replace("\n", " / ").strip() for cell in row.cells]
                if any(cells):
                    parts.append(" | ".join(cells))
                if sum(map(len, parts)) > OfficeDocument.MAX_CHARS:
                    raise ValueError("Office document extracted text exceeds the 16,000 character limit")
        text = "\n".join(parts).strip()
        return OfficeDocument(filename, text[:OfficeDocument.MAX_CHARS], "docx", len(parts))
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("DOCX document could not be parsed safely") from exc


def load_xlsx_document(filename: str, content: bytes) -> OfficeDocument:
    """Extract bounded worksheet values and formulas without evaluating formulas."""
    _validate_package(filename, content, ".xlsx")
    workbook = None
    try:
        from openpyxl import load_workbook

        workbook = load_workbook(io.BytesIO(content), read_only=True, data_only=False)
        if len(workbook.sheetnames) > OfficeDocument.MAX_SHEETS:
            raise ValueError("XLSX workbook exceeds the 20-sheet limit")
        parts: list[str] = []
        cell_count = 0
        for sheet in workbook.worksheets:
            if sheet.max_row and sheet.max_row > OfficeDocument.MAX_ROWS_PER_SHEET:
                raise ValueError("XLSX worksheet exceeds the 2,000-row limit")
            if sheet.max_column and sheet.max_column > OfficeDocument.MAX_COLUMNS_PER_SHEET:
                raise ValueError("XLSX worksheet exceeds the 50-column limit")
            parts.append(f"[Sheet: {sheet.title}]")
            for row in sheet.iter_rows():
                values = []
                for cell in row:
                    cell_count += 1
                    if cell_count > OfficeDocument.MAX_CELLS:
                        raise ValueError("XLSX workbook exceeds the 20,000-cell extraction limit")
                    value = cell.value
                    if value is None:
                        values.append("")
                    elif isinstance(value, (str, int, float, bool)):
                        values.append(str(value))
                    else:
                        values.append(str(value))
                if any(values):
                    parts.append(" | ".join(values))
                if sum(map(len, parts)) > OfficeDocument.MAX_CHARS:
                    raise ValueError("Office document extracted text exceeds the 16,000 character limit")
        text = "\n".join(parts).strip()
        return OfficeDocument(filename, text[:OfficeDocument.MAX_CHARS], "xlsx", cell_count)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("XLSX workbook could not be parsed safely") from exc
    finally:
        if workbook is not None:
            workbook.close()
