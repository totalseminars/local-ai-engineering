# test_stream_client.py
# ── Test client: consuming SSE with httpx (Episode 6.05) ──────────────────
import httpx, json


def stream_from_service(prompt: str, api_key: str = ""):
    """Consume the SSE stream from our FastAPI service."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": "llama3.1:8b",
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
    }
    with httpx.stream(
        "POST",
        "http://localhost:8000/v1/chat/completions/stream",   # the 6.05 route; /v1/chat/completions with stream=true works too
        json=payload,
        headers=headers,
        timeout=120.0,
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line or not line.startswith("data: "):
                continue
            data_str = line[len("data: "):]
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
                token = chunk["choices"][0]["delta"].get("content", "")
                if token:
                    print(token, end="", flush=True)
            except json.JSONDecodeError:
                continue
    print()  # Newline after stream


if __name__ == "__main__":
    stream_from_service("What is RAG and why does it matter?")

    # ── Consuming with the openai Python client (works automatically) ──────────
    from openai import OpenAI
    client = OpenAI(
        base_url="http://localhost:8000/v1",
        api_key="your-api-key-here"
    )
    with client.chat.completions.create(
        model="llama3.1:8b",
        messages=[{"role": "user", "content": "Explain quantization in 3 sentences."}],
        stream=True,
    ) as stream:
        for chunk in stream:
            if chunk.choices[0].delta.content:
                print(chunk.choices[0].delta.content, end="", flush=True)
    print()
