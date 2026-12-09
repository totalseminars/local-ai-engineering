# src/app/routes/chat.py
import logging
import time
from fastapi import APIRouter, Depends, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from src.app.config import get_settings, Settings
from src.app.models import (
    ChatRequest, ChatResponse, ChatStreamChunk,
    Choice, ChatMessage, DeltaContent, StreamChoice, Usage
)
from local_ai_client import LocalAIClient

router = APIRouter(tags=["Chat"])
logger = logging.getLogger(__name__)


def get_client(settings: Settings = Depends(get_settings)) -> LocalAIClient:
    return LocalAIClient(
        base_url=f"{settings.ollama_base_url}/v1",
        model=settings.default_model,
        timeout=settings.llm_timeout,
    )


@router.post("/chat/completions", response_model=ChatResponse)
async def chat_completions(
    request: ChatRequest,
    client: LocalAIClient = Depends(get_client),
    settings: Settings = Depends(get_settings),
):
    model = request.model or settings.default_model
    messages = [m.model_dump() for m in request.messages]

    # Route to streaming or blocking based on request.stream
    if request.stream:
        return _stream_response(client, model, messages, request)
    return await _blocking_response(client, model, messages, request)


async def _blocking_response(client, model, messages, request) -> ChatResponse:
    try:
        # client.complete() is a blocking HTTP call: run it in a worker thread so
        # the event loop stays free to serve other requests while the model generates.
        content = await run_in_threadpool(
            client.complete,
            prompt=messages[-1]["content"],
            history=messages[:-1],
            temperature=request.temperature,
            max_tokens=request.max_tokens,
        )
        return ChatResponse(
            model=model,
            choices=[Choice(message=ChatMessage(content=content))],
        )
    except Exception as e:
        logger.error("Chat completion failed: %s", e)
        raise HTTPException(status_code=503, detail=str(e))


def _stream_response(client, model, messages, request) -> StreamingResponse:
    chunk_id = f"chatcmpl-local-{int(time.time())}"
    created = int(time.time())

    def generate():
        # Opening chunk with role
        first = ChatStreamChunk(
            id=chunk_id, created=created, model=model,
            choices=[StreamChoice(delta=DeltaContent(role="assistant"))]
        )
        yield f"data: {first.model_dump_json()}\n\n"

        for token in client.stream(
            prompt=messages[-1]["content"],
            history=messages[:-1],
            temperature=request.temperature,
            max_tokens=request.max_tokens,
        ):
            chunk = ChatStreamChunk(
                id=chunk_id, created=created, model=model,
                choices=[StreamChoice(delta=DeltaContent(content=token))]
            )
            yield f"data: {chunk.model_dump_json()}\n\n"

        # Closing [DONE] sentinel: required by OpenAI SSE protocol
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",   # Disable nginx buffering
        },
    )
