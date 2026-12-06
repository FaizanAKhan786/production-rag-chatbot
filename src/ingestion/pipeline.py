import time
from typing import Optional

from src.config import settings
from src.ingestion.chunker import chunk_document
from src.ingestion.embedder import ChunkEmbedder
from src.ingestion.loader import load_corpus, load_document
from src.ingestion.metadata import Chunk
from src.logging_config import get_logger
from src.retrieval.bm25_index import BM25Index
from src.retrieval.vector_store import VectorStore

logger = get_logger(__name__)


def get_indexed_hashes(vector_store: VectorStore) -> set[str]:
    """Get the set of file hashes already indexed in the vector store (paginated)."""
    try:
        hashes = set()
        for meta in vector_store.get_all_metadatas():
            if "file_hash" in meta and meta["file_hash"]:
                hashes.add(meta["file_hash"])
        return hashes
    except Exception as e:
        logger.warning("failed_to_get_indexed_hashes", error=str(e))
        return set()


def rebuild_bm25_index(
    vector_store: VectorStore,
    bm25_index: Optional[BM25Index] = None,
) -> BM25Index:
    """Rebuild and persist the BM25 index across all chunks currently in VectorStore."""
    all_stored, chunk_sources = vector_store.get_all_chunks_with_sources()
    target = bm25_index or BM25Index()
    target.build(all_stored, chunk_sources=chunk_sources)
    target.save(str(settings.bm25_pickle_path))
    return target


def ingest_single_file(
    file_path: str,
    vector_store: Optional[VectorStore] = None,
    embedder: Optional[ChunkEmbedder] = None,
    bm25_index: Optional[BM25Index] = None,
    force_reindex: bool = False,
) -> dict:
    """Ingest a single document file into VectorStore and rebuild BM25 index.

    Designed for live API uploads so pre-loaded models can be reused without cold startup.
    """
    t_start = time.perf_counter()
    text, doc_info = load_document(file_path)
    if not text.strip():
        return {"status": "empty_document", "file_name": doc_info.file_name, "file_hash": doc_info.file_hash, "chunks": 0}

    vs = vector_store or VectorStore()
    if not force_reindex and doc_info.file_hash in get_indexed_hashes(vs):
        return {
            "status": "already_indexed",
            "file_name": doc_info.file_name,
            "file_hash": doc_info.file_hash,
            "chunks": 0,
        }

    chunks = chunk_document(text, doc_info)
    if not chunks:
        return {"status": "no_chunks", "file_name": doc_info.file_name, "file_hash": doc_info.file_hash, "chunks": 0}

    emb = embedder or ChunkEmbedder()
    embeddings = emb.embed_chunks(chunks)
    vs.add_chunks(chunks, embeddings)
    rebuild_bm25_index(vs, bm25_index=bm25_index)

    total_s = round(time.perf_counter() - t_start, 2)
    stats = {
        "status": "success",
        "file_name": doc_info.file_name,
        "file_hash": doc_info.file_hash,
        "chunks": len(chunks),
        "total_time_s": total_s,
    }
    logger.info("single_file_ingestion_complete", **stats)
    return stats


def run_ingestion_pipeline(
    corpus_dir: str | None = None,
    force_reindex: bool = False,
) -> dict:
    """Run the full ingestion pipeline: load → chunk → embed → index.

    Args:
        corpus_dir: Path to corpus directory. Uses config default if None.
        force_reindex: If True, reindex all documents regardless of existing index.

    Returns:
        Dict with ingestion statistics.
    """
    corpus_dir = corpus_dir or settings.corpus_dir
    t_start = time.perf_counter()

    # 1. Load documents
    logger.info("ingestion_started", corpus_dir=corpus_dir)
    documents = load_corpus(corpus_dir)
    if not documents:
        logger.warning("no_documents_found", corpus_dir=corpus_dir)
        return {"status": "no_documents", "documents": 0, "chunks": 0}

    t_load = time.perf_counter()

    # 2. Initialize stores
    vector_store = VectorStore()

    # 3. Check existing index for deduplication
    if not force_reindex:
        indexed_hashes = get_indexed_hashes(vector_store)
        documents = [
            (text, doc_info)
            for text, doc_info in documents
            if doc_info.file_hash not in indexed_hashes
        ]
        if not documents:
            logger.info("all_documents_already_indexed")
            return {"status": "already_indexed", "documents": 0, "chunks": 0}
        logger.info("new_documents_to_index", count=len(documents))

    # 4. Chunk all documents
    all_chunks: list[Chunk] = []
    for text, doc_info in documents:
        chunks = chunk_document(text, doc_info)
        all_chunks.extend(chunks)

    t_chunk = time.perf_counter()
    logger.info("chunking_complete", total_chunks=len(all_chunks))

    if not all_chunks:
        logger.warning("no_chunks_produced")
        return {"status": "no_chunks", "documents": len(documents), "chunks": 0}

    # 5. Embed all chunks
    embedder = ChunkEmbedder()
    embeddings = embedder.embed_chunks(all_chunks)
    t_embed = time.perf_counter()

    # 6. Store in ChromaDB
    vector_store.add_chunks(all_chunks, embeddings)
    t_store = time.perf_counter()

    # 7. Rebuild BM25 index over all chunks in ChromaDB
    rebuild_bm25_index(vector_store)
    t_bm25 = time.perf_counter()

    stats = {
        "status": "success",
        "documents": len(documents),
        "chunks": len(all_chunks),
        "embedding_dim": int(embeddings.shape[1]),
        "load_time_s": round(t_load - t_start, 2),
        "chunk_time_s": round(t_chunk - t_load, 2),
        "embed_time_s": round(t_embed - t_chunk, 2),
        "store_time_s": round(t_store - t_embed, 2),
        "bm25_time_s": round(t_bm25 - t_store, 2),
        "total_time_s": round(t_bm25 - t_start, 2),
    }

    logger.info("ingestion_complete", **stats)
    return stats
