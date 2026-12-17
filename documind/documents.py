from dataclasses import dataclass
from io import BytesIO
from pathlib import Path


@dataclass(frozen=True)
class Page:
    page_number: int
    text: str


class DocumentLoadError(ValueError):
    """Raised when a file cannot be read as a supported document."""


def load_document(filename: str, content: bytes) -> list[Page]:
    """Extract text while preserving source page numbers where available."""
    extension = Path(filename).suffix.lower()

    if extension == ".pdf":
        return _load_pdf(filename, content)
    if extension == ".docx":
        return _load_docx(filename, content)
    if extension == ".txt":
        return _load_txt(filename, content)

    raise DocumentLoadError(
        f"Unsupported file type for {filename!r}. Upload a PDF, DOCX, or TXT file."
    )


def _load_pdf(filename: str, content: bytes) -> list[Page]:
    try:
        from pypdf import PdfReader

        reader = PdfReader(BytesIO(content), strict=False)
        return [
            Page(page_number=index, text=page.extract_text() or "")
            for index, page in enumerate(reader.pages, start=1)
        ]
    except Exception as exc:
        raise DocumentLoadError(
            f"Could not read {filename!r} as a PDF. The file may be damaged or encrypted."
        ) from exc


def _load_docx(filename: str, content: bytes) -> list[Page]:
    try:
        from docx import Document

        document = Document(BytesIO(content))
        parts = [
            paragraph.text
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        ]
        for table in document.tables:
            parts.extend(
                " | ".join(cell.text.strip() for cell in row.cells)
                for row in table.rows
            )
        return [Page(page_number=1, text="\n".join(parts))]
    except Exception as exc:
        raise DocumentLoadError(
            f"Could not read {filename!r} as a DOCX document."
        ) from exc


def _load_txt(filename: str, content: bytes) -> list[Page]:
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DocumentLoadError(
            f"Could not decode {filename!r}. Save the text file as UTF-8 and try again."
        ) from exc
    return [Page(page_number=1, text=text)]
