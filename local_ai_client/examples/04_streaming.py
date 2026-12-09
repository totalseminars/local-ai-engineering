"""Episode 5.06 - Streaming Responses in Python (stream=True)."""
import ollama
from openai import OpenAI


# ── Streaming with Ollama SDK ──────────────────────────────────────────────
def stream_chat_ollama(prompt: str, model: str = "llama3.1:8b") -> str:
    """Stream response tokens as they're generated. Returns the full text at end."""
    full_response = ""
    stream = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        stream=True  # The only change from non-streaming
    )
    print("Assistant: ", end="", flush=True)
    for chunk in stream:
        token = chunk.message.content
        print(token, end="", flush=True)   # Print each token immediately
        full_response += token
    print()  # Newline after response
    return full_response


# ── Streaming with OpenAI client ───────────────────────────────────────────
def stream_chat_openai(
    client: OpenAI,
    prompt: str,
    model: str,
    system: str = ""
) -> str:
    """Stream using the OpenAI-compatible client."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    full_response = ""
    with client.chat.completions.create(
        model=model,
        messages=messages,
        stream=True,
        temperature=0.7,
        max_tokens=2048,
    ) as stream:
        print("Assistant: ", end="", flush=True)
        for chunk in stream:
            delta = chunk.choices[0].delta
            if delta.content:
                print(delta.content, end="", flush=True)
                full_response += delta.content
    print()
    return full_response


# ── Streaming to a callback (for web apps, logging, etc.) ──────────────────
from typing import Callable


def stream_with_callback(
    client: OpenAI,
    prompt: str,
    model: str,
    on_token: Callable[[str], None],
    on_complete: Callable[[str], None] | None = None
) -> str:
    """Stream tokens to a callback — decouples streaming from display logic."""
    messages = [{"role": "user", "content": prompt}]
    full_response = ""
    with client.chat.completions.create(
        model=model, messages=messages, stream=True
    ) as stream:
        for chunk in stream:
            delta = chunk.choices[0].delta
            if delta.content:
                on_token(delta.content)
                full_response += delta.content
    if on_complete:
        on_complete(full_response)
    return full_response


# ── Async streaming with httpx (for FastAPI or async applications) ──────────
import asyncio, httpx, json


async def stream_async(prompt: str, model: str = "llama3.1:8b") -> str:
    """Async streaming — essential for non-blocking web application integration."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True
    }
    full_response = ""
    async with httpx.AsyncClient(timeout=120.0) as client:
        async with client.stream(
            "POST",
            "http://localhost:11434/api/chat",
            json=payload
        ) as response:
            async for line in response.aiter_lines():
                if line:
                    data = json.loads(line)
                    token = data.get("message", {}).get("content", "")
                    print(token, end="", flush=True)
                    full_response += token
                    if data.get("done"):
                        break
    print()
    return full_response


if __name__ == "__main__":
    # Example: stream to a list (for buffering in a web app)
    tokens = []
    result = stream_with_callback(
        client=OpenAI(base_url="http://localhost:11434/v1", api_key="ollama"),
        prompt="Explain RAG in three sentences.",
        model="llama3.1:8b",
        on_token=lambda t: tokens.append(t),
        on_complete=lambda full: print(f"\nTotal tokens generated: {len(tokens)}")
    )

    # Run the async function
    asyncio.run(stream_async("What is vLLM and why does it matter?"))
