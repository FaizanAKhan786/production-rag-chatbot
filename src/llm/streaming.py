"""Async streaming utilities for the RAG chatbot."""
from __future__ import annotations

import json
import time
from typing import AsyncIterator, Awaitable, Callable, Optional

from src.config import settings
from src.llm.client import LLMClient
from src.llm.prompting import (
    assemble_context,
    build_messages,
    build_citation_objects,
    NO_CONTEXT_RESPONSE,
)
from src.logging_config import get_logger

logger = get_logger(__name__)


async def stream_rag_response(
    query: str,
    scored_chunks: list[dict],
    llm_client: LLMClient,
    history: Optional[list[dict]] = None,
    session_id: Optional[str] = None,
    rewritten_query: Optional[str] = None,
    was_rewritten: bool = False,
    timings: Optional[dict] = None,
    on_complete: Optional[Callable[[str, list[dict]], Awaitable[None] | None]] = None,
) -> AsyncIterator[dict]:
    """Stream a RAG response as a series of SSE-compatible events.

    Yields dicts that should be serialized as SSE events:
    - {"event": "meta", "data": json} with session_id and rewritten query metadata
    - {"event": "token", "data": "..."} for each token
    - {"event": "done", "data": json} with citations, timings, session_id, rewritten_query
    - {"event": "error", "data": json} on unexpected failure
    """
    t_start = time.perf_counter()
    base_timings = dict(timings or {})

    yield {
        "event": "meta",
        "data": json.dumps({
            "session_id": session_id,
            "rewritten_query": rewritten_query or query,
            "was_rewritten": was_rewritten,
        }),
    }

    async def _notify_complete(answer_text: str, cited: list[dict]) -> None:
        if on_complete is None:
            return
        res = on_complete(answer_text, cited)
        if hasattr(res, "__await__"):
            await res

    # Handle no-context case
    if not scored_chunks:
        words = NO_CONTEXT_RESPONSE.split(" ")
        for i, word in enumerate(words):
            token = word if i == 0 else " " + word
            yield {"event": "token", "data": token}

        await _notify_complete(NO_CONTEXT_RESPONSE, [])
        base_timings["llm_total_ms"] = round((time.perf_counter() - t_start) * 1000, 1)
        yield {
            "event": "done",
            "data": json.dumps({
                "session_id": session_id,
                "rewritten_query": rewritten_query or query,
                "was_rewritten": was_rewritten,
                "citations": [],
                "timings": base_timings,
                "no_context": True,
            }),
        }
        return

    # Assemble context and build prompt with bounded multi-turn history
    context = assemble_context(scored_chunks)
    messages = build_messages(
        query=query,
        context=context,
        history=history,
        max_history_turns=settings.max_history_turns,
    )

    full_answer = ""

    try:
        async for token in llm_client.generate_stream(messages):
            full_answer += token
            yield {"event": "token", "data": token}

        t_end = time.perf_counter()
        citations = build_citation_objects(full_answer, scored_chunks)
        await _notify_complete(full_answer, citations)

        base_timings["llm_total_ms"] = round((t_end - t_start) * 1000, 1)
        yield {
            "event": "done",
            "data": json.dumps({
                "session_id": session_id,
                "rewritten_query": rewritten_query or query,
                "was_rewritten": was_rewritten,
                "citations": citations,
                "timings": base_timings,
                "no_context": False,
            }),
        }

    except Exception as e:
        provider = getattr(llm_client, "provider_name", "ollama")
        logger.warning("llm_offline_fallback", provider=provider, error=str(e), error_type=type(e).__name__)

        offline_parts = [
            "⚠️ **LLM Backend Offline**: The local Ollama service at `"
            + settings.ollama_base_url
            + "` is not running.\n\n"
            + "*To enable generative answers, start Ollama: `ollama run "
            + settings.ollama_model
            + "`*\n\n"
            + "**Retrieved & Reranked Grounding Passages:**\n"
        ]

        fallback_chunks = scored_chunks[:3]
        for i, chunk in enumerate(fallback_chunks):
            meta = chunk.get("metadata", {})
            src = meta.get("source_file", "document")
            sec = meta.get("section_breadcrumb", "")
            offline_parts.append(
                f"\n\n**[{i+1}] Source: `{src}` {sec}**:\n> {chunk.get('text', '').strip()[:350]}...\n"
            )

        fallback_text = "".join(offline_parts)
        for word in fallback_text.split(" "):
            yield {"event": "token", "data": word + " "}

        t_end = time.perf_counter()
        cite_refs = " ".join(f"[{i+1}]" for i in range(len(fallback_chunks)))
        citations = build_citation_objects(cite_refs, scored_chunks)
        await _notify_complete(fallback_text, citations)

        base_timings["llm_total_ms"] = round((t_end - t_start) * 1000, 1)
        yield {
            "event": "done",
            "data": json.dumps({
                "session_id": session_id,
                "rewritten_query": rewritten_query or query,
                "was_rewritten": was_rewritten,
                "citations": citations,
                "timings": base_timings,
                "no_context": False,
                "offline_fallback": True,
            }),
        }
