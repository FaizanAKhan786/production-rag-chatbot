"""Unit tests for paginated VectorStore, source-filtered BM25, and OpenAICompatibleClient."""
import json
import numpy as np
import httpx
import pytest

from src.config import settings
from src.ingestion.metadata import Chunk, ChunkMetadata
from src.llm.client import OllamaClient, OpenAICompatibleClient, create_llm_client
from src.retrieval.bm25_index import BM25Index
from src.retrieval.vector_store import VectorStore


def _make_chunk(cid: str, source: str, file_hash: str, idx: int, text: str, header: str) -> Chunk:
    return Chunk(
        text=text,
        metadata=ChunkMetadata(
            chunk_id=cid,
            source_file=source,
            file_hash=file_hash,
            chunk_index=idx,
            header_1=header,
            section_breadcrumb=f"[{header}]",
        ),
    )


def test_vector_store_pagination_filter_and_delete(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "chroma_persist_dir", str(tmp_path / "chroma"))
    monkeypatch.setattr(settings, "chroma_collection", "unit_test_vs")

    vs = VectorStore()
    # Force multi-page pagination (max_batch=2 across 5 chunks)
    vs._max_batch = 2

    chunks = [
        _make_chunk("a_0", "alpha.md", "hash_alpha", 0, "Alpha intro on neural scaling.", "Intro"),
        _make_chunk("a_1", "alpha.md", "hash_alpha", 1, "Alpha methods on scaling laws.", "Methods"),
        _make_chunk("a_2", "alpha.md", "hash_alpha", 2, "Alpha results on scaling.", "Results"),
        _make_chunk("b_0", "beta.md", "hash_beta", 0, "Beta intro on quantum qubits.", "Quantum"),
        _make_chunk("b_1", "beta.md", "hash_beta", 1, "Beta hardware limits in NISQ.", "Hardware"),
    ]
    emb = np.zeros((5, 1024), dtype=np.float32)
    for i in range(5):
        emb[i, 0] = 1.0 if i < 3 else 0.0
        emb[i, 1] = 1.0 if i >= 3 else 0.0

    vs.add_chunks(chunks, emb)

    # Paginated fetches must return all 5 items despite _max_batch = 2
    all_chunks, sources_map = vs.get_all_chunks_with_sources()
    assert len(all_chunks) == 5
    assert sources_map["a_1"] == "alpha.md"
    assert sources_map["b_0"] == "beta.md"

    docs = vs.list_documents()
    assert len(docs) == 2
    assert docs[0]["source_file"] == "alpha.md"
    assert docs[0]["chunk_count"] == 3
    assert docs[1]["source_file"] == "beta.md"
    assert docs[1]["chunk_count"] == 2

    # Source-filtered vector query matching alpha's vector but restricted to beta.md
    q = np.zeros((1024,), dtype=np.float32)
    q[0] = 1.0
    filtered = vs.query(q, top_k=5, source_filter=["beta.md"])
    assert len(filtered) == 2
    assert all(r["metadata"]["source_file"] == "beta.md" for r in filtered)

    # Batched delete removes all 3 chunks of alpha.md
    deleted = vs.delete_document("hash_alpha")
    assert deleted == 3
    remaining_docs = vs.list_documents()
    assert len(remaining_docs) == 1
    assert remaining_docs[0]["file_hash"] == "hash_beta"


def test_bm25_source_filtering_and_empty_rebuild(tmp_path):
    bm25 = BM25Index()
    chunks = [
        ("c1", "Hybrid retrieval improves recall in academic search."),
        ("c2", "Hybrid retrieval combines sparse BM25 and dense vectors."),
        ("c3", "Quantum error correction requires surface codes."),
    ]
    sources = {"c1": "paper_a.md", "c2": "paper_b.md", "c3": "paper_b.md"}
    bm25.build(chunks, chunk_sources=sources)

    res_b = bm25.query("hybrid retrieval", top_k=5, allowed_sources=["paper_b.md"])
    assert [cid for cid, _ in res_b] == ["c2"]

    pickle_path = str(tmp_path / "bm25_sources.pickle")
    bm25.save(pickle_path)

    reloaded = BM25Index()
    reloaded.load(pickle_path)
    res_a = reloaded.query("hybrid retrieval", top_k=5, allowed_sources=["paper_a.md"])
    assert [cid for cid, _ in res_a] == ["c1"]

    reloaded.build([])
    assert reloaded.is_built is False
    assert reloaded.size == 0


@pytest.mark.asyncio
async def test_openai_compatible_client_and_factory():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "gpt-4o-mini"}]})
        if request.url.path.endswith("/chat/completions"):
            body = json.loads(request.content.decode("utf-8"))
            if body.get("stream"):
                sse_body = (
                    'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n'
                    'data: {"choices":[{"delta":{"content":" world"}}]}\n\n'
                    'data: {"choices":[{"delta":{"content":"!"}}]}\n\n'
                    "data: [DONE]\n\n"
                )
                return httpx.Response(
                    200,
                    content=sse_body.encode("utf-8"),
                    headers={"content-type": "text/event-stream"},
                )
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "Full OpenAI response"}}]},
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport, base_url="https://api.example.com/v1") as async_http:
        client = OpenAICompatibleClient(
            base_url="https://api.example.com/v1",
            api_key="test-key",
            model="gpt-4o-mini",
            http_client=async_http,
        )
        assert await client.health_check() is True
        assert await client.generate([{"role": "user", "content": "Hi"}]) == "Full OpenAI response"

        tokens = []
        async for tok in client.generate_stream([{"role": "user", "content": "Hi"}]):
            tokens.append(tok)
        assert tokens == ["Hello", " world", "!"]

    assert isinstance(create_llm_client("ollama"), OllamaClient)
    assert isinstance(create_llm_client("openai"), OpenAICompatibleClient)
