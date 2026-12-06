"""Document management endpoints: list, live upload + index, and delete."""
import asyncio
from pathlib import Path
import re

from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from src.api.schemas import (
    DocumentDeleteResponse,
    DocumentListResponse,
    DocumentSummary,
    DocumentUploadResponse,
)
from src.config import settings
from src.ingestion.metadata import compute_file_hash
from src.ingestion.pipeline import ingest_single_file, rebuild_bm25_index
from src.logging_config import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/documents", tags=["Documents"])

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".markdown", ".txt"}


def _sanitize_filename(raw_name: str | None) -> str:
    """Strip directory traversal and unsafe characters from uploaded filenames."""
    base = Path(raw_name or "").name.strip()
    base = re.sub(r"[^A-Za-z0-9._ -]", "_", base)
    return base


@router.get("", response_model=DocumentListResponse)
async def list_documents(request: Request) -> DocumentListResponse:
    """List all indexed documents with chunk counts and top-level sections."""
    vs = request.app.state.vector_store
    docs = await asyncio.to_thread(vs.list_documents)
    total_chunks = await asyncio.to_thread(vs.collection.count)
    return DocumentListResponse(
        documents=[DocumentSummary(**d) for d in docs],
        total_chunks=total_chunks,
    )


@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(request: Request, file: UploadFile = File(...)) -> DocumentUploadResponse:
    """Upload a PDF, Markdown, or text file and immediately index it into ChromaDB & BM25."""
    safe_name = _sanitize_filename(file.filename)
    if not safe_name:
        raise HTTPException(status_code=400, detail="Invalid or missing filename.")

    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Supported types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )

    max_bytes = settings.max_upload_mb * 1024 * 1024
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {settings.max_upload_mb} MB.",
        )

    corpus_dir = Path(settings.corpus_dir)
    corpus_dir.mkdir(parents=True, exist_ok=True)
    target_path = corpus_dir / safe_name

    # Avoid overwriting a different file with the same name
    if target_path.exists():
        stem = target_path.stem
        counter = 1
        while (corpus_dir / f"{stem}_{counter}{ext}").exists():
            counter += 1
        target_path = corpus_dir / f"{stem}_{counter}{ext}"

    target_path.write_bytes(content)

    state = request.app.state
    index_lock: asyncio.Lock = getattr(state, "index_lock", asyncio.Lock())

    async with index_lock:
        try:
            stats = await asyncio.to_thread(
                ingest_single_file,
                str(target_path),
                vector_store=state.vector_store,
                embedder=state.embedder,
                bm25_index=state.bm25_index,
            )
        except Exception as exc:
            logger.error("document_upload_indexing_failed", file=safe_name, error=str(exc))
            target_path.unlink(missing_ok=True)
            raise HTTPException(status_code=500, detail=f"Failed to index document: {exc}")

    # Clean up duplicate file copy if content hash already existed
    if stats.get("status") == "already_indexed" and target_path.exists():
        target_path.unlink(missing_ok=True)

    total_chunks = await asyncio.to_thread(state.vector_store.collection.count)
    return DocumentUploadResponse(
        status=stats.get("status", "success"),
        file_name=stats.get("file_name", safe_name),
        file_hash=stats.get("file_hash", ""),
        chunks_added=stats.get("chunks", 0),
        total_chunks=total_chunks,
    )


@router.delete("/{file_hash}", response_model=DocumentDeleteResponse)
async def delete_document(request: Request, file_hash: str) -> DocumentDeleteResponse:
    """Delete an indexed document by file_hash and rebuild the BM25 index."""
    state = request.app.state
    index_lock: asyncio.Lock = getattr(state, "index_lock", asyncio.Lock())

    async with index_lock:
        deleted = await asyncio.to_thread(state.vector_store.delete_document, file_hash)
        if deleted == 0:
            raise HTTPException(status_code=404, detail="Document not found.")

        # Remove matching source file from corpus_dir if present
        corpus_dir = Path(settings.corpus_dir)
        if corpus_dir.exists():
            for candidate in corpus_dir.rglob("*"):
                if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_EXTENSIONS:
                    try:
                        if compute_file_hash(str(candidate)) == file_hash:
                            candidate.unlink(missing_ok=True)
                    except OSError:
                        pass

        await asyncio.to_thread(
            rebuild_bm25_index,
            state.vector_store,
            bm25_index=state.bm25_index,
        )

    total_chunks = await asyncio.to_thread(state.vector_store.collection.count)
    return DocumentDeleteResponse(
        status="deleted",
        file_hash=file_hash,
        deleted_chunks=deleted,
        total_chunks=total_chunks,
    )
