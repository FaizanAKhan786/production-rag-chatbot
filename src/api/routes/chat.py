"""Chat and session management endpoints supporting multi-turn SSE streaming."""
import asyncio
import time
from typing import AsyncIterator

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from src.api.schemas import (
    ChatRequest,
    SessionDetailResponse,
    SessionListResponse,
)
from src.config import settings
from src.llm.streaming import stream_rag_response
from src.logging_config import get_logger
from src.retrieval.query_rewriter import QueryRewriter

logger = get_logger(__name__)

router = APIRouter(tags=["Chat"])


def _format_sse(event_type: str, data_content: str) -> str:
    """Format a standard SSE event safely, supporting multi-line payloads."""
    lines = data_content.splitlines() if data_content else [""]
    if data_content.endswith("\n"):
        lines.append("")
    data_block = "\n".join(f"data: {line}" for line in lines)
    return f"event: {event_type}\n{data_block}\n\n"


@router.post("/chat")
async def chat_endpoint(request: Request, body: ChatRequest):
    """Executes query rewriting, hybrid retrieval, reranking, and streams SSE response."""
    state = request.app.state
    query = body.query
    conv_store = getattr(state, "conversation_store", None)

    # Resolve session and prior conversation history
    session_id = body.session_id
    history: list[dict] = []
    if conv_store is not None:
        session_id = conv_store.ensure_session(session_id=session_id, title=query[:60])
        history = conv_store.get_history(session_id, max_turns=settings.max_history_turns)
    if not history and body.history:
        history = [{"role": t.role, "content": t.content} for t in body.history]

    async def event_generator() -> AsyncIterator[str]:
        # Step 0: Conversational Query Rewriting (only calls LLM if history exists)
        rewriter = getattr(state, "query_rewriter", None)
        if rewriter is None or getattr(rewriter, "_llm", None) is not state.llm_client:
            rewriter = QueryRewriter(state.llm_client)

        rewrite_res = await rewriter.rewrite(
            query=query,
            history=history,
            enabled=body.rewrite_query,
        )
        search_query = rewrite_res.rewritten_query

        # Step 1: Hybrid Retrieval (offloaded so event loop stays non-blocking)
        t_retrieval_start = time.perf_counter()
        source_filter = [s for s in body.source_filter if s] or None
        try:
            candidates = await asyncio.to_thread(
                state.hybrid_retriever.retrieve,
                search_query,
                source_filter=source_filter,
            )
        except Exception as e:
            logger.error("retrieval_failed", error=str(e))
            candidates = []
        retrieval_ms = round((time.perf_counter() - t_retrieval_start) * 1000, 1)

        # Step 2: Cross-Encoder Reranking (top 15 candidates to optimize throughput)
        t_rerank_start = time.perf_counter()
        try:
            scored_chunks = await asyncio.to_thread(
                state.reranker.rerank, search_query, candidates[:15]
            )
        except Exception as e:
            logger.error("rerank_failed", error=str(e))
            scored_chunks = candidates[:6]
        rerank_ms = round((time.perf_counter() - t_rerank_start) * 1000, 1)

        retrieved_chunk_ids = [c.get("chunk_id", "") for c in scored_chunks]

        logger.info(
            "query_retrieval_pipeline_complete",
            session_id=session_id,
            query=query[:60],
            rewritten_query=search_query[:60] if rewrite_res.was_rewritten else None,
            was_rewritten=rewrite_res.was_rewritten,
            rewrite_ms=rewrite_res.latency_ms,
            retrieval_ms=retrieval_ms,
            rerank_ms=rerank_ms,
            total_candidates=len(candidates),
            filtered_chunks=len(scored_chunks),
            retrieved_chunk_ids=retrieved_chunk_ids,
        )

        def persist_turn(answer_text: str, citations: list[dict]) -> None:
            if conv_store is not None and session_id:
                conv_store.append_turn(
                    session_id=session_id,
                    user_query=query,
                    assistant_answer=answer_text,
                    rewritten_query=search_query if rewrite_res.was_rewritten else None,
                    citations=citations,
                )

        try:
            async for item in stream_rag_response(
                query=query,
                scored_chunks=scored_chunks,
                llm_client=state.llm_client,
                history=history,
                session_id=session_id,
                rewritten_query=search_query,
                was_rewritten=rewrite_res.was_rewritten,
                timings={
                    "rewrite_ms": rewrite_res.latency_ms,
                    "retrieval_ms": retrieval_ms,
                    "rerank_ms": rerank_ms,
                },
                on_complete=persist_turn,
            ):
                if await request.is_disconnected():
                    logger.info("client_disconnected_stream_aborted", session_id=session_id)
                    break

                event_type = item.get("event", "token")
                data_content = item.get("data", "")
                yield _format_sse(event_type, data_content)
        except Exception as exc:
            logger.error("sse_generation_exception", error=str(exc))
            yield _format_sse("error", str(exc))

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/sessions", response_model=SessionListResponse)
async def list_sessions(request: Request, limit: int = 20) -> SessionListResponse:
    """List recent multi-turn conversation sessions."""
    conv_store = getattr(request.app.state, "conversation_store", None)
    if conv_store is None:
        return SessionListResponse(sessions=[])
    return SessionListResponse(sessions=conv_store.list_sessions(limit=min(max(limit, 1), 100)))


@router.get("/sessions/{session_id}", response_model=SessionDetailResponse)
async def get_session(request: Request, session_id: str) -> SessionDetailResponse:
    """Retrieve a session and all persisted messages."""
    conv_store = getattr(request.app.state, "conversation_store", None)
    if conv_store is None:
        raise HTTPException(status_code=404, detail="Session store unavailable.")
    session = conv_store.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    return SessionDetailResponse(**session)


@router.delete("/sessions/{session_id}")
async def delete_session(request: Request, session_id: str) -> dict:
    """Delete a conversation session."""
    conv_store = getattr(request.app.state, "conversation_store", None)
    if conv_store is None:
        raise HTTPException(status_code=404, detail="Session store unavailable.")
    deleted = conv_store.delete_session(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found.")
    return {"status": "deleted", "session_id": session_id}
