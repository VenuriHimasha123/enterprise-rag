import hashlib
import io
import re
from pathlib import Path

from pypdf import PdfReader

from rag.models import Document, Page

SUPPORTED = {".pdf", ".md", ".markdown", ".txt"}


class UnsupportedFileType(ValueError):
    pass


def compute_doc_id(data: bytes) -> str:
    # content hash: re-uploading the same file is idempotent, an edited file gets a new id
    return hashlib.sha256(data).hexdigest()[:16]


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)   # "employ-\nee" -> "employee"
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_pdf(data: bytes) -> list[Page]:
    reader = PdfReader(io.BytesIO(data))
    pages = []
    for i, page in enumerate(reader.pages, start=1):   # page by page -> every chunk keeps its page number
        text = clean_text(page.extract_text() or "")
        if text:
            pages.append(Page(text=text, page=i))
    return pages


def load_text(data: bytes) -> list[Page]:
    text = clean_text(data.decode("utf-8", errors="replace"))
    return [Page(text=text)] if text else []


def load_bytes(data: bytes, filename: str) -> Document:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED:
        raise UnsupportedFileType(f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED))}")
    pages = load_pdf(data) if ext == ".pdf" else load_text(data)
    if not pages:
        # scanned PDFs have no text layer; they need OCR (future improvement)
        raise UnsupportedFileType(f"No extractable text in '{filename}' (scanned PDF? OCR is not supported)")
    return Document(doc_id=compute_doc_id(data), source=Path(filename).name, pages=pages,
                    is_markdown=ext in {".md", ".markdown"})
