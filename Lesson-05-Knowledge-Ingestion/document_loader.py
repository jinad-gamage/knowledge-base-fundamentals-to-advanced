import hashlib
import re
import unicodedata
from pathlib import Path

import pymupdf

from config import CHUNK_OVERLAP, MAX_CHUNK_SIZE, SUPPORTED_EXTENSIONS


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def generate_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def discover_documents(raw_dir: Path) -> list[Path]:
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw document directory not found: {raw_dir}")
    return sorted(path for path in raw_dir.rglob("*")
                  if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS)


def load_document(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        with pymupdf.open(str(path)) as document:
            text = "\n\n".join(page.get_text("text", sort=True) for page in document)
    elif path.suffix.lower() in {".txt", ".md"}:
        text = path.read_text(encoding="utf-8-sig")
    else:
        raise ValueError(f"Unsupported file type: {path.suffix}")
    text = clean_text(text)
    if not text:
        raise ValueError("No extractable text. Empty files and scanned PDFs need additional processing/OCR.")
    return text


def chunk_document(text: str, chunk_size: int = MAX_CHUNK_SIZE,
                   overlap: int = CHUNK_OVERLAP) -> list[str]:
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > 0 and 0 <= overlap < chunk_size.")
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk)
        if end == len(text):
            break
        start = end - overlap
    return chunks
