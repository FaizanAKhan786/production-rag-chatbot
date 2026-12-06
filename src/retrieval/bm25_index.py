import pickle
from pathlib import Path
import re

import numpy as np
from rank_bm25 import BM25Okapi

from src.logging_config import get_logger

logger = get_logger(__name__)


def tokenize(text: str) -> list[str]:
    """Simple tokenizer: lowercase + extract alphanumeric words.

    Must be consistent between indexing and querying.
    """
    return re.findall(r"\w+", text.lower())


class BM25Index:
    """BM25 sparse retrieval index with source-filtering and persistence.

    Wraps rank_bm25.BM25Okapi with save/load and top-K query support.
    """

    def __init__(self) -> None:
        self._bm25: BM25Okapi | None = None
        self._chunk_ids: list[str] = []
        self._chunk_texts: list[str] = []
        self._chunk_sources: list[str] = []

    @property
    def is_built(self) -> bool:
        return self._bm25 is not None

    @property
    def size(self) -> int:
        return len(self._chunk_ids)

    def build(
        self,
        chunks: list[tuple[str, str]],
        chunk_sources: dict[str, str] | None = None,
    ) -> None:
        """Build the BM25 index from chunks.

        Args:
            chunks: List of (chunk_id, chunk_text) tuples.
            chunk_sources: Optional mapping of chunk_id -> source_file for filtering.
        """
        if not chunks:
            self._bm25 = None
            self._chunk_ids = []
            self._chunk_texts = []
            self._chunk_sources = []
            logger.warning("bm25_build_empty_corpus")
            return

        sources_map = chunk_sources or {}
        self._chunk_ids = [cid for cid, _ in chunks]
        self._chunk_texts = [text for _, text in chunks]
        self._chunk_sources = [sources_map.get(cid, "") for cid in self._chunk_ids]

        tokenized_corpus = [tokenize(text) for text in self._chunk_texts]
        self._bm25 = BM25Okapi(tokenized_corpus)

        logger.info("bm25_index_built", num_chunks=len(self._chunk_ids))

    def query(
        self,
        text: str,
        top_k: int = 40,
        allowed_sources: list[str] | None = None,
    ) -> list[tuple[str, float]]:
        """Query the BM25 index, optionally restricted to specific source_file names.

        Args:
            text: Query text.
            top_k: Number of top results to return.
            allowed_sources: Optional list of source_file names to restrict results.

        Returns:
            List of (chunk_id, bm25_score) tuples, sorted by score descending.
        """
        if not self.is_built:
            raise RuntimeError("BM25 index not built. Call build() first.")

        tokenized_query = tokenize(text)
        scores = np.asarray(self._bm25.get_scores(tokenized_query), dtype=np.float64)

        if allowed_sources and self._chunk_sources:
            allowed_set = set(allowed_sources)
            mask = np.array(
                [src in allowed_set for src in self._chunk_sources],
                dtype=bool,
            )
            scores = np.where(mask, scores, 0.0)

        top_k = min(top_k, len(self._chunk_ids))
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = [
            (self._chunk_ids[idx], float(scores[idx]))
            for idx in top_indices
            if scores[idx] > 0
        ]
        return results

    def save(self, path: str) -> None:
        """Save the BM25 index to a pickle file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        data = {
            "chunk_ids": self._chunk_ids,
            "chunk_texts": self._chunk_texts,
            "chunk_sources": self._chunk_sources,
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)
        logger.info("bm25_index_saved", path=path, num_chunks=len(self._chunk_ids))

    def load(self, path: str) -> None:
        """Load a BM25 index from a pickle file and rebuild."""
        with open(path, "rb") as f:
            data = pickle.load(f)

        self._chunk_ids = data["chunk_ids"]
        self._chunk_texts = data["chunk_texts"]
        self._chunk_sources = data.get("chunk_sources", [""] * len(self._chunk_ids))

        if not self._chunk_ids:
            self._bm25 = None
            return

        tokenized_corpus = [tokenize(text) for text in self._chunk_texts]
        self._bm25 = BM25Okapi(tokenized_corpus)

        logger.info("bm25_index_loaded", path=path, num_chunks=len(self._chunk_ids))
