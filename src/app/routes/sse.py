# src/app/routes/sse.py
# Episode 6.05 — Streaming SSE responses over HTTP: the hand-formatted SSE generator.
# routes/chat.py streams through _stream_response(); this module is the same protocol
# written out explicitly so every part of the wire format is visible.
import json
import time
from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from src.app.config import get_settings, Settings
from src.app.models import ChatRequest
from src.app.routes.chat import get_client
from local_ai_client import LocalAIClient

router = APIRouter()

# ── Hand-formatted SSE generator (same protocol as routes/chat.py _stream_response) ──
# Key elements:
# 1. StreamingResponse with media_type="text/event-stream"
# 2. Each chunk formatted as "data: {json}\n\n"
# 3. [DONE] sentinel at the end
# 4. X-Accel-Buffering: no header to prevent nginx buffering
def generate_sse(client, model, messages, request):
    chunk_id = f"chatcmpl-local-{int(time.time())}"
    created = int(time.time())

    def sse(delta: dict, finish_reason: str | None = None) -> str:
        # json.dumps handles every escape (quotes, newlines, backslashes, unicode)
        chunk = {
            "id": chunk_id, "object": "chat.completion.chunk",
            "created": created, "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
        return f"data: {json.dumps(chunk)}\n\n"

    # First chunk: send role
    yield sse({"role": "assistant"})

    # Content chunks: one per token
    for token in client.stream(prompt=messages[-1]["content"],
                               history=messages[:-1]):
        yield sse({"content": token})

    # Final chunk: finish_reason=stop
    yield sse({}, finish_reason="stop")
    yield "data: [DONE]\n\n"


def sse_response(client, model, messages, request) -> StreamingResponse:
    """Wrap generate_sse() in a StreamingResponse with the headers that keep proxies from buffering."""
    return StreamingResponse(
        generate_sse(client, model, messages, request),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/chat/completions/stream", include_in_schema=True, summary="Always-streaming variant of /chat/completions (Episode 6.05)")
async def chat_completions_stream(
    request: ChatRequest,
    client: LocalAIClient = Depends(get_client),
    settings: Settings = Depends(get_settings),
):
    """Same request body as /chat/completions, but always streams via generate_sse()."""
    model = request.model or settings.default_model
    messages = [m.model_dump() for m in request.messages]
    return sse_response(client, model, messages, request)
