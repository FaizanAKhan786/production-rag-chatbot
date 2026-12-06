from collections import defaultdict
from pathlib import Path
from typing import Iterator

import chromadb
from chromadb.config import Settings as ChromaSettings
import numpy as np

from src.config import settings
from src.ingestion.metadata import Chunk
from src.logging_config import get_logger

logger = get_logger(__name__)


class VectorStore:
    """ChromaDB vector store wrapper with batch-safe, paginated operations."""

    def __init__(self) -> None:
        Path(settings.chroma_persist_dir).mkdir(parents=True, exist_ok=True)

        self._client = chromadb.PersistentClient(
            path=settings.chroma_persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=settings.chroma_collection,
            metadata={"hnsw:space": "cosine"},
        )
        self._max_batch = min(self._client.get_max_batch_size(), 500)
        logger.info(
            "vector_store_initialized",
            collection=settings.chroma_collection,
            existing_count=self._collection.count(),
            max_batch=self._max_batch,
        )

    @property
    def collection(self):
        return self._collection

    def _iter_batches(self, include: list[str]) -> Iterator[dict]:
        """Iterate over the entire collection in SQLite-safe batch sizes."""
        total = self._collection.count()
        if total == 0:
            return
        for offset in range(0, total, self._max_batch):
            batch = self._collection.get(
                include=include,
                limit=self._max_batch,
                offset=offset,
            )
            if not batch.get("ids"):
                break
            yield batch

    def add_chunks(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        """Add chunks to the vector store in batches."""
        ids = [c.metadata.chunk_id for c in chunks]
        documents = [c.text for c in chunks]
        metadatas = [c.metadata.to_chroma_metadata() for c in chunks]
        emb_list = embeddings.tolist()

        for i in range(0, len(ids), self._max_batch):
            end = min(i + self._max_batch, len(ids))
            self._collection.upsert(
                ids=ids[i:end],
                documents=documents[i:end],
                embeddings=emb_list[i:end],
                metadatas=metadatas[i:end],
            )
            logger.debug("batch_upserted", batch_start=i, batch_end=end)

        logger.info("chunks_stored", count=len(ids), total=self._collection.count())

    def query(
        self,
        embedding: np.ndarray,
        top_k: int = 40,
        source_filter: list[str] | None = None,
    ) -> list[dict]:
        """Query the vector store, optionally filtered to specific source_file names.

        Args:
            embedding: Query embedding vector.
            top_k: Number of results.
            source_filter: Optional list of source_file names to restrict search.

        Returns:
            List of dicts with keys: chunk_id, text, metadata, distance.
            Distance is cosine distance (1 - similarity): 0.0 = identical.
        """
        count = self._collection.count()
        if count == 0:
            return []

        where_clause = None
        if source_filter:
            cleaned = [s for s in source_filter if s]
            if len(cleaned) == 1:
                where_clause = {"source_file": cleaned[0]}
            elif len(cleaned) > 1:
                where_clause = {"source_file": {"$in": cleaned}}

        query_kwargs: dict = {
            "query_embeddings": [embedding.tolist()],
            "n_results": min(top_k, count),
            "include": ["documents", "metadatas", "distances"],
        }
        if where_clause is not None:
            query_kwargs["where"] = where_clause

        results = self._collection.query(**query_kwargs)

        output = []
        if results["ids"] and results["ids"][0]:
            for i, chunk_id in enumerate(results["ids"][0]):
                output.append({
                    "chunk_id": chunk_id,
                    "text": results["documents"][0][i] if results["documents"] else "",
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "distance": results["distances"][0][i] if results["distances"] else 1.0,
                })

        return output

    def get_chunks(self, ids: list[str]) -> list[dict]:
        """Get chunks by IDs, batch-safe."""
        output = []
        for i in range(0, len(ids), self._max_batch):
            batch_ids = ids[i : i + self._max_batch]
            results = self._collection.get(
                ids=batch_ids,
                include=["documents", "metadatas"],
            )
            for j, chunk_id in enumerate(results["ids"]):
                output.append({
                    "chunk_id": chunk_id,
                    "text": results["documents"][j] if results["documents"] else "",
                    "metadata": results["metadatas"][j] if results["metadatas"] else {},
                })
        return output

    def get_all_metadatas(self) -> list[dict]:
        """Fetch all chunk metadata dicts using paginated batch queries."""
        metadatas: list[dict] = []
        for batch in self._iter_batches(include=["metadatas"]):
            metadatas.extend(m or {} for m in (batch.get("metadatas") or []))
        return metadatas

    def get_all_chunks(self) -> list[tuple[str, str]]:
        """Get all (chunk_id, text) pairs using paginated batch queries."""
        chunks, _ = self.get_all_chunks_with_sources()
        return chunks

    def get_all_chunks_with_sources(self) -> tuple[list[tuple[str, str]], dict[str, str]]:
        """Get all (chunk_id, text) pairs and chunk_id -> source_file mapping."""
        chunks: list[tuple[str, str]] = []
        chunk_sources: dict[str, str] = {}
        for batch in self._iter_batches(include=["documents", "metadatas"]):
            ids = batch.get("ids") or []
            docs = batch.get("documents") or []
            metas = batch.get("metadatas") or []
            for idx, chunk_id in enumerate(ids):
                text = docs[idx] if idx < len(docs) and docs[idx] is not None else ""
                meta = metas[idx] if idx < len(metas) and metas[idx] else {}
                chunks.append((chunk_id, text))
                chunk_sources[chunk_id] = str(meta.get("source_file", ""))
        return chunks, chunk_sources

    def list_documents(self) -> list[dict]:
        """Aggregate indexed document summaries from stored chunk metadata."""
        docs: dict[str, dict] = {}
        sections_map: dict[str, set[str]] = defaultdict(set)

        for meta in self.get_all_metadatas():
            file_hash = meta.get("file_hash")
            if not file_hash:
                continue
            if file_hash not in docs:
                docs[file_hash] = {
                    "file_hash": file_hash,
                    "source_file": meta.get("source_file", "unknown"),
                    "chunk_count": 0,
                }
            docs[file_hash]["chunk_count"] += 1
            header = meta.get("header_1") or ""
            if header:
                sections_map[file_hash].add(header)

        result = []
        for file_hash, info in docs.items():
            info["sections"] = sorted(sections_map[file_hash])[:8]
            result.append(info)
        return sorted(result, key=lambda d: d["source_file"].lower())

    def delete_document(self, file_hash: str) -> int:
        """Delete all chunks belonging to a file_hash in batch-safe steps."""
        deleted = 0
        while True:
            batch = self._collection.get(
                where={"file_hash": file_hash},
                include=[],
                limit=self._max_batch,
            )
            ids = batch.get("ids") or []
            if not ids:
                break
            self._collection.delete(ids=ids)
            deleted += len(ids)
        if deleted:
            logger.info("document_deleted_from_store", file_hash=file_hash, deleted_chunks=deleted)
        return deleted

    def health_check(self) -> bool:
        """Check if the vector store is accessible."""
        try:
            self._collection.count()
            return True
        except Exception as e:
            logger.error("vector_store_health_check_failed", error=str(e))
            return False
