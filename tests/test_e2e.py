"""End-to-end API tests for health check, rate limiting, and chat endpoint."""
import pytest
from unittest.mock import AsyncMock, patch
from starlette.testclient import TestClient

from src.api.main import app
from src.api.schemas import HealthResponse


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "components" in data
    assert "vector_store" in data["components"]


def test_chat_query_validation(client):
    # Empty query
    res = client.post("/chat", json={"query": "   "})
    assert res.status_code == 422

    # Missing query
    res2 = client.post("/chat", json={})
    assert res2.status_code == 422


def test_rate_limiting_enforcement(client):
    # Send rapid requests to exceed rate limit (configured via mock or loop)
    # The client can fire requests; with a small rate limit it should trigger 429
    from src.api.middleware import rate_limiter
    rate_limiter.buckets.clear()
    rate_limiter.capacity = 3.0
    rate_limiter.refill_rate = 0.0  # no refill during test

    # 3 allowed
    for _ in range(3):
        res = client.post("/chat", json={"query": "test query"})
        assert res.status_code == 200

    # 4th request must be rejected with 429
    res_blocked = client.post("/chat", json={"query": "test query"})
    assert res_blocked.status_code == 429
    assert res_blocked.json()["error"] == "Too Many Requests"

    # Reset rate limiter
    rate_limiter.capacity = 100.0
    rate_limiter.refill_rate = 100.0 / 60.0
    rate_limiter.buckets.clear()


@pytest.mark.asyncio
async def test_chat_stream_mocked(client):
    # Mock LLM streaming to verify SSE event structure
    async def mock_stream(messages, **kwargs):
        yield "Deep"
        yield " learning"
        yield " uses [1]."

    mock_llm = AsyncMock()
    mock_llm.generate_stream = mock_stream
    mock_llm.health_check.return_value = True

    orig_llm = app.state.llm_client
    app.state.llm_client = mock_llm
    try:
        res = client.post("/chat", json={"query": "What does deep learning use?"})
        assert res.status_code == 200
        assert "text/event-stream" in res.headers["content-type"]

        body = res.text
        assert "event: meta" in body
        assert "event: token" in body
        assert "event: done" in body
    finally:
        app.state.llm_client = orig_llm


@pytest.mark.asyncio
async def test_multiturn_session_and_query_rewrite(client):
    import json

    async def mock_stream(messages, **kwargs):
        yield "Answer with [1]."

    mock_llm = AsyncMock()
    mock_llm.generate_stream = mock_stream
    mock_llm.generate.return_value = "What is the complexity of multi-head attention?"
    mock_llm.health_check.return_value = True

    orig_llm = app.state.llm_client
    app.state.llm_client = mock_llm
    session_id = "e2e-multiturn-session"
    app.state.conversation_store.delete_session(session_id)

    try:
        # Turn 1: no history -> no rewrite call
        res1 = client.post("/chat", json={"query": "Explain multi-head attention.", "session_id": session_id})
        assert res1.status_code == 200
        assert "event: meta" in res1.text
        mock_llm.generate.assert_not_called()

        # Turn 2: follow-up -> triggers query rewrite + includes Turn 1 in history
        res2 = client.post("/chat", json={"query": "What is its complexity?", "session_id": session_id})
        assert res2.status_code == 200
        mock_llm.generate.assert_awaited_once()

        # Verify meta event contains rewritten query
        meta_line = next(line for line in res2.text.splitlines() if line.startswith("data: ") and "rewritten_query" in line)
        meta_payload = json.loads(meta_line.removeprefix("data: "))
        assert meta_payload["session_id"] == session_id
        assert meta_payload["was_rewritten"] is True
        assert meta_payload["rewritten_query"] == "What is the complexity of multi-head attention?"

        # Verify session REST endpoints
        list_res = client.get("/sessions")
        assert list_res.status_code == 200
        assert any(s["session_id"] == session_id for s in list_res.json()["sessions"])

        detail_res = client.get(f"/sessions/{session_id}")
        assert detail_res.status_code == 200
        detail = detail_res.json()
        assert len(detail["messages"]) == 4
        assert detail["messages"][2]["rewritten_query"] == "What is the complexity of multi-head attention?"

        del_res = client.delete(f"/sessions/{session_id}")
        assert del_res.status_code == 200
        assert client.get(f"/sessions/{session_id}").status_code == 404
    finally:
        app.state.llm_client = orig_llm


@pytest.mark.asyncio
async def test_documents_upload_filter_and_delete(client, tmp_path, monkeypatch):
    from pathlib import Path
    from src.config import settings

    # Isolate corpus_dir to tmp_path so tests do not mutate real data/corpus
    monkeypatch.setattr(settings, "corpus_dir", str(tmp_path / "corpus"))

    # Reject unsupported file type and empty file
    bad_ext = client.post(
        "/documents/upload",
        files={"file": ("malware.exe", b"binary", "application/octet-stream")},
    )
    assert bad_ext.status_code == 400

    empty_file = client.post(
        "/documents/upload",
        files={"file": ("empty.md", b"", "text/markdown")},
    )
    assert empty_file.status_code == 400

    # Upload a unique markdown document
    md_content = (
        "# Nebula Photonics Protocol\n\n"
        "## Optical Lattice Calibration\n\n"
        "Nebula Photonics Protocol achieves sub-picosecond phase locking using strontium waveguides.\n"
    ).encode("utf-8")

    upload_res = client.post(
        "/documents/upload",
        files={"file": ("nebula_photonics.md", md_content, "text/markdown")},
    )
    assert upload_res.status_code == 200
    uploaded = upload_res.json()
    assert uploaded["status"] == "success"
    assert uploaded["file_name"] == "nebula_photonics.md"
    assert uploaded["chunks_added"] >= 1
    file_hash = uploaded["file_hash"]

    # Confirm document appears in GET /documents
    docs_res = client.get("/documents")
    assert docs_res.status_code == 200
    docs = docs_res.json()["documents"]
    assert any(d["file_hash"] == file_hash and d["source_file"] == "nebula_photonics.md" for d in docs)

    # Mock LLM and query scoped strictly to the newly uploaded document
    async def mock_stream(messages, **kwargs):
        yield "Sub-picosecond phase locking [1]."

    mock_llm = AsyncMock()
    mock_llm.generate_stream = mock_stream
    mock_llm.health_check.return_value = True
    orig_llm = app.state.llm_client
    app.state.llm_client = mock_llm
    try:
        chat_res = client.post(
            "/chat",
            json={
                "query": "What does Nebula Photonics Protocol achieve with waveguides?",
                "source_filter": ["nebula_photonics.md"],
            },
        )
        assert chat_res.status_code == 200
        assert "nebula_photonics.md" in chat_res.text
    finally:
        app.state.llm_client = orig_llm

    # Delete the uploaded document and confirm cleanup
    del_res = client.delete(f"/documents/{file_hash}")
    assert del_res.status_code == 200
    assert del_res.json()["deleted_chunks"] >= 1
    assert not (Path(settings.corpus_dir) / "nebula_photonics.md").exists()

    # Second delete must return 404
    assert client.delete(f"/documents/{file_hash}").status_code == 404
