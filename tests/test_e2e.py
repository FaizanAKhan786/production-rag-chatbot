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
