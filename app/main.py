"""Web app: upload text or PDF files and search them. Run with `uvicorn app.main:build --factory`."""
import io
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from pypdf import PdfReader

from app.retrieval import Index, chunk_text, minilm

MAX_BYTES = 5 * 1024 * 1024


def create_app(index: Index) -> FastAPI:
    app = FastAPI(title="RAG retrieval")

    @app.get("/")
    def home() -> FileResponse:
        return FileResponse(Path(__file__).with_name("index.html"))

    @app.post("/documents")
    def upload(file: UploadFile) -> dict:
        name = Path(file.filename or "upload").name
        data = file.file.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "File is larger than 5 MB")
        if any(c.source == name for c in index.chunks):
            raise HTTPException(409, "A file with this name is already indexed")
        try:
            if name.lower().endswith(".pdf"):
                text = "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages)
            elif name.lower().endswith((".txt", ".md")):
                text = data.decode("utf-8")
            else:
                raise HTTPException(415, "Upload a .pdf, .txt or .md file")
        except HTTPException:
            raise
        except Exception as error:
            raise HTTPException(422, "The file could not be read") from error
        chunks = chunk_text(name, text)
        if not chunks:
            raise HTTPException(422, "No text found in the file")
        index.add(chunks)
        return {"source": name, "chunks": len(chunks)}

    @app.get("/search")
    def search(q: str = Query(min_length=1, max_length=500), k: int = Query(5, ge=1, le=20)) -> list[dict]:
        return [{"source": c.source, "chunk": c.index, "text": c.text} for c in index.search(q, k)]

    return app


def build() -> FastAPI:
    embed = None if os.getenv("RAG_BM25_ONLY") else minilm()
    return create_app(Index(embed))
