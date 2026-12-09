# src/app/models.py
from __future__ import annotations
from enum import Enum
from typing import Literal
from pydantic import BaseModel, Field
import time


# ── Shared types ───────────────────────────────────────────────────────────
class Role(str, Enum):
    system    = "system"
    user      = "user"
    assistant = "assistant"


class Message(BaseModel):
    role: Role
    content: str = Field(..., min_length=1, max_length=32768)
    model_config = {"use_enum_values": True}


# ── Chat request ───────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    """OpenAI-compatible chat completion request."""
    model: str | None = Field(
        default=None,
        description="Model to use. Falls back to DEFAULT_MODEL env var."
    )
    messages: list[Message] = Field(
        ..., min_length=1,
        description="Conversation history. Must include at least one user message."
    )
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, gt=0, le=32768)
    stream: bool = Field(
        default=False,
        description="If true, stream tokens via Server-Sent Events."
    )

    @property
    def last_user_message(self) -> str | None:
        for msg in reversed(self.messages):
            if msg.role == Role.user:
                return msg.content
        return None


# ── Chat response ──────────────────────────────────────────────────────────
class ChatMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str


class Choice(BaseModel):
    index: int = 0
    message: ChatMessage
    finish_reason: Literal["stop", "length"] = "stop"


class Usage(BaseModel):
    prompt_tokens: int = 0      # Ollama doesn't always provide this
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatResponse(BaseModel):
    """OpenAI-compatible chat completion response."""
    id: str = Field(default_factory=lambda: f"chatcmpl-local-{int(time.time())}")
    object: Literal["chat.completion"] = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[Choice]
    usage: Usage = Field(default_factory=Usage)


# ── Streaming chunk ────────────────────────────────────────────────────────
class DeltaContent(BaseModel):
    role: str | None = None
    content: str | None = None


class StreamChoice(BaseModel):
    index: int = 0
    delta: DeltaContent
    finish_reason: str | None = None


class ChatStreamChunk(BaseModel):
    """OpenAI-compatible streaming chunk."""
    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int
    model: str
    choices: list[StreamChoice]


# ── Health & model info ────────────────────────────────────────────────────
class HealthResponse(BaseModel):
    status: Literal["ok", "degraded", "error"]
    ollama_reachable: bool
    default_model: str
    version: str


class ModelInfo(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "local"


class ModelsResponse(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelInfo]


# ── Error response ─────────────────────────────────────────────────────────
class ErrorDetail(BaseModel):
    message: str
    type: str
    code: str | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail
