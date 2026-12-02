from pathlib import Path
from datetime import date
import hashlib, uuid, re
import fitz
from docx import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

def extract_file(path: str | Path) -> list[dict]:
    path = Path(path)
    suffix = path.suffix.lower()
    pages = []
    if suffix == ".pdf":
        with fitz.open(path) as pdf:
            for number, page in enumerate(pdf, start=1):
                pages.append({"page": number, "text": page.get_text("text")})
    elif suffix == ".docx":
        doc = Document(path)
        text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        pages.append({"page": 1, "text": text})
    elif suffix in {".txt", ".md"}:
        pages.append({"page": 1, "text": path.read_text(encoding="utf-8")})
    else:
        raise ValueError(f"Unsupported file type: {suffix}")
    return pages

def fixed_chunks(text: str, size=512, overlap=50) -> list[str]:
    # Word-based approximation of token chunking, with a visible overlap.
    words = text.split()
    if not words:
        return []
    chunks, start = [], 0
    step = max(1, size - overlap)
    while start < len(words):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
        start += step
    return chunks

def sentence_chunks(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]

def recursive_chunks(text: str, size=512, overlap=50) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    return splitter.split_text(text) if text.strip() else []

def stable_chunk_id(source: str, page: int, text: str) -> str:
    identity = f"{Path(source).name}|{page}|{text.strip()}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, identity))

def chunk_documents(paths: list[str | Path], size=512, overlap=50) -> list[dict]:
    records = []
    for path in paths:
        path = Path(path)
        for page_data in extract_file(path):
            text = page_data["text"]
            for index, chunk in enumerate(recursive_chunks(text, size, overlap)):
                records.append({
                    "id": stable_chunk_id(str(path), page_data["page"], chunk),
                    "text": chunk,
                    "source": path.name,
                    "page": page_data["page"],
                    "section": next((line.strip("# ").strip() for line in text.splitlines()
                                     if line.strip().startswith("#")), "General"),
                    "created_date": date.today().isoformat(),
                    "chunk_index": index,
                    "doc_type": path.suffix.lstrip(".").upper(),
                })
    return records

def describe_chunk(chunk: dict) -> str:
    return (f'{chunk["source"]}, page {chunk["page"]}, '
            f'section "{chunk["section"]}", chunk {chunk["chunk_index"]}')
