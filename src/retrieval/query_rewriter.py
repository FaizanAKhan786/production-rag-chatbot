"""Conversational query rewriting for multi-turn RAG retrieval."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
import re
import time

from src.config import settings
from src.llm.client import LLMClient
from src.logging_config import get_logger

logger = get_logger(__name__)

QUERY_REWRITE_SYSTEM_PROMPT = """You are a search query rewriter for a document retrieval system.
Given a conversation history and a follow-up user question, rewrite the follow-up question into a concise, self-contained standalone search query that resolves pronouns, coreferences, and implicit topics from the history.

Rules:
1. Do NOT answer the question.
2. Output ONLY the standalone search query text — no explanations, no quotes, no prefixes.
3. Preserve key technical terms, acronyms, and entities from the conversation.
4. If the follow-up question is already standalone and unambiguous, return it unchanged."""

_PREFIX_RE = re.compile(
    r"^(?:rewritten\s*query|standalone\s*query|search\s*query|query)\s*:\s*",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RewriteResult:
    """Result of conversational query rewriting."""

    original_query: str
    rewritten_query: str
    was_rewritten: bool
    latency_ms: float
    fallback_used: bool = False


def _format_history_for_rewrite(history: list[dict], max_turns: int = 4) -> str:
    """Format recent turns compactly for the query rewrite prompt."""
    recent = history[-(max_turns * 2) :]
    lines = []
    for msg in recent:
        role = "User" if msg.get("role") == "user" else "Assistant"
        content = (msg.get("content") or "").strip().replace("\n", " ")
        if len(content) > 400:
            content = content[:400] + "..."
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines)


def _clean_rewritten_output(raw: str, original_query: str) -> str:
    """Normalize and validate rewritten query text."""
    lines = [line.strip() for line in raw.strip().splitlines() if line.strip()]
    cleaned = lines[0] if lines else ""
    cleaned = _PREFIX_RE.sub("", cleaned).strip()
    cleaned = cleaned.strip('"\'`').strip()

    if not cleaned or len(cleaned) > settings.max_query_length:
        return original_query
    return cleaned


class QueryRewriter:
    """Rewrites follow-up questions into standalone search queries using the LLM."""

    def __init__(self, llm_client: LLMClient) -> None:
        self._llm = llm_client

    async def rewrite(
        self,
        query: str,
        history: list[dict],
        enabled: bool | None = None,
    ) -> RewriteResult:
        """Rewrite a query using recent conversation history.

        Fast-paths immediately with no LLM call when history is empty or rewriting is disabled.
        Falls back cleanly to the original query on timeout or LLM errors.
        """
        should_rewrite = settings.enable_query_rewrite if enabled is None else enabled
        if not should_rewrite or not history:
            return RewriteResult(
                original_query=query,
                rewritten_query=query,
                was_rewritten=False,
                latency_ms=0.0,
            )

        history_text = _format_history_for_rewrite(history, max_turns=settings.max_history_turns)
        if not history_text:
            return RewriteResult(
                original_query=query,
                rewritten_query=query,
                was_rewritten=False,
                latency_ms=0.0,
            )

        messages = [
            {"role": "system", "content": QUERY_REWRITE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Conversation History:\n{history_text}\n\n"
                    f"Follow-up Question: {query}\n\n"
                    "Standalone Search Query:"
                ),
            },
        ]

        t_start = time.perf_counter()
        try:
            raw = await asyncio.wait_for(
                self._llm.generate(messages, temperature=0.0, max_tokens=128),
                timeout=settings.query_rewrite_timeout_s,
            )
            latency_ms = round((time.perf_counter() - t_start) * 1000, 1)
            rewritten = _clean_rewritten_output(raw, query)
            was_rewritten = rewritten.lower() != query.strip().lower()

            logger.info(
                "query_rewrite_complete",
                original_query=query[:80],
                rewritten_query=rewritten[:80],
                was_rewritten=was_rewritten,
                latency_ms=latency_ms,
            )
            return RewriteResult(
                original_query=query,
                rewritten_query=rewritten,
                was_rewritten=was_rewritten,
                latency_ms=latency_ms,
                fallback_used=False,
            )
        except Exception as e:
            latency_ms = round((time.perf_counter() - t_start) * 1000, 1)
            logger.warning(
                "query_rewrite_fallback",
                error=str(e),
                error_type=type(e).__name__,
                latency_ms=latency_ms,
            )
            return RewriteResult(
                original_query=query,
                rewritten_query=query,
                was_rewritten=False,
                latency_ms=latency_ms,
                fallback_used=True,
            )
