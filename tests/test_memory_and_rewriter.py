"""Unit tests for multi-turn ConversationStore, QueryRewriter, and multi-turn prompting."""
from unittest.mock import AsyncMock
import pytest

from src.llm.memory import ConversationStore
from src.llm.prompting import build_messages
from src.retrieval.query_rewriter import QueryRewriter


def test_conversation_store_lifecycle(tmp_path):
    db_file = str(tmp_path / "sessions.db")
    store = ConversationStore(db_file)

    sid = store.ensure_session()
    assert sid

    # Append 3 turns
    store.append_turn(sid, "What is attention?", "Attention maps queries to keys.", citations=[{"chunk_id": "c1"}])
    store.append_turn(
        sid,
        "What is its complexity?",
        "Quadratic in sequence length [1].",
        rewritten_query="What is the computational complexity of attention?",
        citations=[{"chunk_id": "c2", "source_file": "paper.md", "text_preview": "...", "score": 0.9, "citation_number": 1}],
    )
    store.append_turn(sid, "And memory?", "Memory scales quadratically too.")

    # Verify bounded max_turns retrieval (last 2 turns = 4 messages)
    recent = store.get_history(sid, max_turns=2)
    assert len(recent) == 4
    assert recent[0]["content"] == "What is its complexity?"
    assert recent[0]["rewritten_query"] == "What is the computational complexity of attention?"
    assert recent[1]["citations"][0]["chunk_id"] == "c2"
    assert recent[2]["content"] == "And memory?"

    # Verify session listing uses first query as title
    sessions = store.list_sessions()
    assert len(sessions) == 1
    assert sessions[0]["session_id"] == sid
    assert sessions[0]["title"] == "What is attention?"
    assert sessions[0]["message_count"] == 6

    # Verify persistence across store instances
    reloaded = ConversationStore(db_file)
    detail = reloaded.get_session(sid)
    assert detail is not None
    assert len(detail["messages"]) == 6

    # Verify delete cascades
    assert reloaded.delete_session(sid) is True
    assert reloaded.get_session(sid) is None
    assert reloaded.delete_session(sid) is False


def test_build_messages_with_history_truncation():
    history = [
        {"role": "user", "content": "Turn 1 question"},
        {"role": "assistant", "content": "Turn 1 answer " + ("x" * 1500)},
        {"role": "user", "content": "Turn 2 question"},
        {"role": "assistant", "content": "Turn 2 answer"},
    ]
    messages = build_messages(
        query="Follow up?",
        context="[1] (source: doc.md)\nSome context",
        history=history,
        max_history_turns=1,
    )
    # System + last 1 turn (2 msgs) + current user = 4 messages
    assert len(messages) == 4
    assert messages[0]["role"] == "system"
    assert messages[1]["content"] == "Turn 2 question"
    assert messages[2]["content"] == "Turn 2 answer"
    assert messages[3] == {"role": "user", "content": "Follow up?"}

    # Verify long assistant messages get truncated when included
    full_messages = build_messages(
        query="Follow up?",
        context="[1] context",
        history=history,
        max_history_turns=2,
    )
    assert len(full_messages[2]["content"]) <= 1203
    assert full_messages[2]["content"].endswith("...")


@pytest.mark.asyncio
async def test_query_rewriter_fast_path_no_history():
    mock_llm = AsyncMock()
    rewriter = QueryRewriter(mock_llm)

    res = await rewriter.rewrite("What is RRF?", history=[])
    assert res.rewritten_query == "What is RRF?"
    assert res.was_rewritten is False
    assert res.fallback_used is False
    mock_llm.generate.assert_not_called()


@pytest.mark.asyncio
async def test_query_rewriter_rewrites_and_cleans_output():
    mock_llm = AsyncMock()
    mock_llm.generate.return_value = 'Rewritten query: "What are the physical hardware limitations of NISQ devices?"\nExtra explanation ignored.'
    rewriter = QueryRewriter(mock_llm)

    history = [
        {"role": "user", "content": "Tell me about NISQ devices."},
        {"role": "assistant", "content": "NISQ devices have 50-100 qubits without error correction."},
    ]
    res = await rewriter.rewrite("What are their limitations?", history=history)

    assert res.was_rewritten is True
    assert res.fallback_used is False
    assert res.rewritten_query == "What are the physical hardware limitations of NISQ devices?"
    mock_llm.generate.assert_awaited_once()


@pytest.mark.asyncio
async def test_query_rewriter_offline_fallback():
    mock_llm = AsyncMock()
    mock_llm.generate.side_effect = ConnectionError("Ollama unreachable")
    rewriter = QueryRewriter(mock_llm)

    history = [{"role": "user", "content": "Explain Grover's algorithm."}]
    res = await rewriter.rewrite("What is its speedup?", history=history)

    assert res.rewritten_query == "What is its speedup?"
    assert res.was_rewritten is False
    assert res.fallback_used is True
