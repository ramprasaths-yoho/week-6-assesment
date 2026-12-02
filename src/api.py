from pathlib import Path
import tempfile
from fastapi import FastAPI, Depends, Header, HTTPException, UploadFile, File
from pydantic import BaseModel, Field
from .config import API_KEY
from .vector_store import search_chunks, upsert_chunks
from .chunking import chunk_documents

app = FastAPI(title="Week 6 Semantic Search API", version="1.0.0")

def verify_api_key(x_api_key: str = Header(default="")):
    if not API_KEY or x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")

class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    doc_type: str | None = None
    min_score: float = Field(default=0.0, ge=0.0, le=1.0)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/search", dependencies=[Depends(verify_api_key)])
def search(request: SearchRequest):
    hits = search_chunks(request.query, request.top_k, request.doc_type, request.min_score)
    return {"query": request.query, "count": len(hits), "results": [
        {"source": h.get("source"), "page": h.get("page"), "section": h.get("section"),
         "score": h.get("score"), "text": h.get("text")} for h in hits
    ]}

@app.post("/documents", dependencies=[Depends(verify_api_key)])
async def upload_documents(files: list[UploadFile] = File(...)):
    allowed = {".pdf", ".docx", ".txt", ".md"}
    saved = []
    with tempfile.TemporaryDirectory() as tmp:
        for upload in files:
            suffix = Path(upload.filename or "").suffix.lower()
            if suffix not in allowed:
                raise HTTPException(status_code=400, detail=f"Unsupported file: {upload.filename}")
            destination = Path(tmp) / Path(upload.filename).name
            destination.write_bytes(await upload.read())
            saved.append(destination)
        chunks = chunk_documents(saved)
        upsert_chunks(chunks)
    return {"indexed_files": len(saved), "chunks": len(chunks)}
