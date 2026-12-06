"""Pydantic schemas for the RAG chatbot API."""
from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator

from src.config import settings


class ChatTurn(BaseModel):
    """Single historical conversation turn passed by client if stateless."""
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=8000)


class ChatRequest(BaseModel):
    """Request payload for /chat."""
    query: str = Field(..., min_length=1, description="User query text")
    session_id: Optional[str] = Field(
        default=None,
        max_length=128,
        description="Optional conversation session ID for server-side multi-turn memory",
    )
    history: list[ChatTurn] = Field(
        default_factory=list,
        description="Optional explicit conversation history (used when session_id is omitted or empty)",
    )
    rewrite_query: Optional[bool] = Field(
        default=None,
        description="Override automatic conversational query rewriting",
    )
    source_filter: list[str] = Field(
        default_factory=list,
        max_length=50,
        description="Optional list of source filenames to scope hybrid retrieval",
    )

    @field_validator("query")
    @classmethod
    def validate_query(cls, v: str) -> str:
        trimmed = v.strip()
        if not trimmed:
            raise ValueError("Query cannot be empty or whitespace only.")
        if len(trimmed) > settings.max_query_length:
            raise ValueError(f"Query length exceeds maximum of {settings.max_query_length} characters.")
        return trimmed


class Citation(BaseModel):
    """Structured citation metadata for source chunks cited by the LLM."""
    chunk_id: str
    source_file: str
    page: Optional[int] = None
    section: Optional[str] = None
    text_preview: str
    score: float
    citation_number: int


class ChatResponse(BaseModel):
    """Non-streaming response structure for /chat."""
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    session_id: Optional[str] = None
    rewritten_query: Optional[str] = None


class SessionSummary(BaseModel):
    """Summary metadata for a stored chat session."""
    session_id: str
    title: str
    message_count: int
    created_at: str
    updated_at: str


class SessionListResponse(BaseModel):
    """Response for listing sessions."""
    sessions: list[SessionSummary] = Field(default_factory=list)


class SessionMessage(BaseModel):
    """Single stored message in a session."""
    role: Literal["user", "assistant"]
    content: str
    rewritten_query: Optional[str] = None
    citations: list[Citation] = Field(default_factory=list)
    created_at: str


class SessionDetailResponse(BaseModel):
    """Full session details including message history."""
    session_id: str
    title: str
    created_at: str
    updated_at: str
    messages: list[SessionMessage] = Field(default_factory=list)


class HealthComponent(BaseModel):
    """Health status for a single system component."""
    status: str  # "healthy" | "unhealthy" | "degraded"
    detail: Optional[str] = None


class HealthResponse(BaseModel):
    """Overall system health status."""
    status: str  # "ok" | "degraded" | "unhealthy"
    components: dict[str, HealthComponent]


class DocumentSummary(BaseModel):
    """Summary of an indexed document in the corpus."""
    file_hash: str
    source_file: str
    chunk_count: int
    sections: list[str] = Field(default_factory=list)


class DocumentListResponse(BaseModel):
    """Response listing all indexed documents."""
    documents: list[DocumentSummary] = Field(default_factory=list)
    total_chunks: int


class DocumentUploadResponse(BaseModel):
    """Response after uploading and indexing a document."""
    status: str
    file_name: str
    file_hash: str
    chunks_added: int
    total_chunks: int


class DocumentDeleteResponse(BaseModel):
    """Response after deleting an indexed document."""
    status: str
    file_hash: str
    deleted_chunks: int
    total_chunks: int
