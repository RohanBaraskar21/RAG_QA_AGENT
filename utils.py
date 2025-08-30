from typing import List, Dict, Any
from io import BytesIO
from PyPDF2 import PdfReader

MAX_CHARS = 1200
OVERLAP = 200

def load_documents(filename: str, raw: bytes) -> List[Dict[str, Any]]:
    name_lower = filename.lower()
    if name_lower.endswith(".pdf"):
        return _load_pdf(filename, raw)
    elif name_lower.endswith(".txt") or name_lower.endswith(".md"):
        text = raw.decode("utf-8", errors="ignore")
        return [{"text": text, "source": filename, "page": 1}]
    else:
        # fallback: best-effort text
        try:
            text = raw.decode("utf-8", errors="ignore")
        except Exception:
            text = ""
        return [{"text": text, "source": filename, "page": 1}]

def _load_pdf(filename: str, raw: bytes) -> List[Dict[str, Any]]:
    out = []
    reader = PdfReader(BytesIO(raw))
    for i, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        out.append({"text": text, "source": filename, "page": i})
    return out

def chunk_text(text: str, max_chars: int = MAX_CHARS, overlap: int = OVERLAP) -> List[str]:
    text = text.replace("\n", " ").strip()
    if len(text) <= max_chars:
        return [text] if text else []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
        if start < 0:
            start = 0
    return chunks
