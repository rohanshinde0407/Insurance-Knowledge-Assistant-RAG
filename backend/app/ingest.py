"""Document parsing and chunking.

Supports PDF, DOCX and plain text. Produces a list of chunks, each carrying
its source file name and (for PDFs) the originating page number so we can show
accurate citations later.
"""
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from pypdf import PdfReader
import docx

from .config import settings


@dataclass
class Chunk:
    text: str
    source: str
    page: Optional[int]
    chunk_index: int


def _read_pdf(path: Path) -> List[tuple[str, Optional[int]]]:
    """Return (text, page_number) per page."""
    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append((text, i))
    return pages


def _read_docx(path: Path) -> List[tuple[str, Optional[int]]]:
    document = docx.Document(str(path))
    text = "\n".join(p.text for p in document.paragraphs if p.text.strip())
    return [(text, None)] if text.strip() else []


def _read_txt(path: Path) -> List[tuple[str, Optional[int]]]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    return [(text, None)] if text.strip() else []


def _clean(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split(text: str, size: int, overlap: int) -> List[str]:
    """Split text into ~`size`-char chunks, breaking on sentence boundaries
    where possible and keeping `overlap` characters of context between chunks.
    """
    text = _clean(text)
    if len(text) <= size:
        return [text] if text else []

    # Break into sentence-ish units first so we don't cut mid-sentence.
    units = re.split(r"(?<=[.!?])\s+|\n{2,}", text)
    chunks: List[str] = []
    current = ""
    for unit in units:
        unit = unit.strip()
        if not unit:
            continue
        if len(current) + len(unit) + 1 <= size:
            current = f"{current} {unit}".strip()
        else:
            if current:
                chunks.append(current)
            # carry overlap from the tail of the previous chunk
            tail = current[-overlap:] if overlap and current else ""
            current = f"{tail} {unit}".strip() if tail else unit
            # a single unit longer than `size` gets hard-split
            while len(current) > size:
                chunks.append(current[:size])
                current = current[size - overlap:]
    if current:
        chunks.append(current)
    return chunks


READERS = {".pdf": _read_pdf, ".docx": _read_docx, ".txt": _read_txt, ".md": _read_txt}


def parse_and_chunk(path: Path, source_name: str) -> List[Chunk]:
    ext = path.suffix.lower()
    reader = READERS.get(ext)
    if reader is None:
        raise ValueError(f"Unsupported file type: {ext}. Use PDF, DOCX, TXT or MD.")

    pages = reader(path)
    chunks: List[Chunk] = []
    idx = 0
    for text, page in pages:
        for piece in _split(text, settings.CHUNK_SIZE, settings.CHUNK_OVERLAP):
            chunks.append(Chunk(text=piece, source=source_name, page=page, chunk_index=idx))
            idx += 1
    return chunks
