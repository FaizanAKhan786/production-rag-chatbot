"""SQLite-backed multi-turn conversation memory store."""
from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from src.logging_config import get_logger

logger = get_logger(__name__)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ConversationStore:
    """Thread-safe SQLite store for multi-turn chat sessions and message history."""

    def __init__(self, db_path: str) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()
        logger.info("conversation_store_initialized", db_path=str(self._db_path))

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    rewritten_query TEXT,
                    citations_json TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_messages_session_id ON messages(session_id, id)"
            )
            conn.commit()

    def ensure_session(self, session_id: Optional[str] = None, title: Optional[str] = None) -> str:
        """Return existing session_id or create a new session."""
        sid = (session_id or "").strip() or str(uuid.uuid4())
        now = _utc_now_iso()
        clean_title = (title or "New Chat").strip()[:80] or "New Chat"

        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT id FROM sessions WHERE id = ?", (sid,)).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO sessions (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                    (sid, clean_title, now, now),
                )
                conn.commit()
        return sid

    def get_history(self, session_id: str, max_turns: Optional[int] = None) -> list[dict]:
        """Return chronological message history for a session.

        Args:
            session_id: Conversation session ID.
            max_turns: If provided, limit to the most recent `max_turns` user/assistant pairs.
        """
        with self._lock, self._connect() as conn:
            if max_turns is not None and max_turns > 0:
                limit = max_turns * 2
                rows = conn.execute(
                    """
                    SELECT role, content, rewritten_query, citations_json, created_at
                    FROM (
                        SELECT id, role, content, rewritten_query, citations_json, created_at
                        FROM messages
                        WHERE session_id = ?
                        ORDER BY id DESC
                        LIMIT ?
                    )
                    ORDER BY id ASC
                    """,
                    (session_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT role, content, rewritten_query, citations_json, created_at
                    FROM messages
                    WHERE session_id = ?
                    ORDER BY id ASC
                    """,
                    (session_id,),
                ).fetchall()

        history: list[dict] = []
        for row in rows:
            citations = []
            if row["citations_json"]:
                try:
                    citations = json.loads(row["citations_json"])
                except json.JSONDecodeError:
                    citations = []
            history.append(
                {
                    "role": row["role"],
                    "content": row["content"],
                    "rewritten_query": row["rewritten_query"],
                    "citations": citations,
                    "created_at": row["created_at"],
                }
            )
        return history

    def append_turn(
        self,
        session_id: str,
        user_query: str,
        assistant_answer: str,
        rewritten_query: Optional[str] = None,
        citations: Optional[list[dict]] = None,
    ) -> str:
        """Persist a completed user + assistant turn to the session."""
        sid = self.ensure_session(session_id=session_id, title=user_query[:60])
        now = _utc_now_iso()
        citations_str = json.dumps(citations or [])

        with self._lock, self._connect() as conn:
            msg_count_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM messages WHERE session_id = ?", (sid,)
            ).fetchone()
            is_first_turn = (msg_count_row["cnt"] == 0) if msg_count_row else True

            conn.execute(
                """
                INSERT INTO messages (session_id, role, content, rewritten_query, citations_json, created_at)
                VALUES (?, 'user', ?, ?, NULL, ?)
                """,
                (sid, user_query, rewritten_query, now),
            )
            conn.execute(
                """
                INSERT INTO messages (session_id, role, content, rewritten_query, citations_json, created_at)
                VALUES (?, 'assistant', ?, NULL, ?, ?)
                """,
                (sid, assistant_answer, citations_str, now),
            )

            if is_first_turn:
                title = user_query.strip().replace("\n", " ")[:60] or "New Chat"
                conn.execute(
                    "UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?",
                    (title, now, sid),
                )
            else:
                conn.execute(
                    "UPDATE sessions SET updated_at = ? WHERE id = ?",
                    (now, sid),
                )
            conn.commit()
        return sid

    def list_sessions(self, limit: int = 20) -> list[dict]:
        """List recent sessions ordered by most recently updated."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT s.id, s.title, s.created_at, s.updated_at,
                       COUNT(m.id) AS message_count
                FROM sessions s
                LEFT JOIN messages m ON m.session_id = s.id
                GROUP BY s.id
                ORDER BY s.updated_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return [
            {
                "session_id": row["id"],
                "title": row["title"],
                "message_count": row["message_count"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
            }
            for row in rows
        ]

    def get_session(self, session_id: str) -> Optional[dict]:
        """Return session metadata and full message history, or None if not found."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT id, title, created_at, updated_at FROM sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                return None

        return {
            "session_id": row["id"],
            "title": row["title"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "messages": self.get_history(session_id),
        }

    def delete_session(self, session_id: str) -> bool:
        """Delete a session and all its messages. Returns True if a session was deleted."""
        with self._lock, self._connect() as conn:
            cursor = conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            conn.commit()
            return cursor.rowcount > 0
