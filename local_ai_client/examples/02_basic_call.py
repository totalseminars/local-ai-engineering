"""Episode 5.04 - Calling a Local LLM from Python: two approaches."""
# ── Approach 1: Ollama Python SDK ──────────────────────────────────────────
import ollama


def chat(prompt: str, model: str = "llama3.1:8b") -> str:
    """Simple single-turn chat using the Ollama SDK."""
    response = ollama.chat(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "You are a helpful AI assistant. Be concise and accurate."
            },
            {
                "role": "user",
                "content": prompt
            }
        ]
    )
    return response.message.content


# ── Multi-turn conversation with message history ───────────────────────────
def chat_with_history(messages: list[dict], model: str = "llama3.1:8b") -> str:
    """Multi-turn chat — pass the full conversation history each time."""
    response = ollama.chat(model=model, messages=messages)
    return response.message.content


# ── Approach 2: Direct REST API with httpx ─────────────────────────────────
import httpx, json

OLLAMA_BASE_URL = "http://localhost:11434"


def chat_rest(prompt: str, model: str = "llama3.1:8b") -> str:
    """Call Ollama REST API directly — portable to any OpenAI-compatible server."""
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a helpful AI assistant."},
            {"role": "user", "content": prompt}
        ],
        "stream": False  # Non-streaming for simplicity here
    }
    response = httpx.post(
        f"{OLLAMA_BASE_URL}/api/chat",
        json=payload,
        timeout=60.0  # Always set a timeout
    )
    response.raise_for_status()
    return response.json()["message"]["content"]


if __name__ == "__main__":
    # Usage
    result = chat("What is quantization in the context of LLMs?")
    print(result)

    # Build a conversation
    conversation = [
        {"role": "system", "content": "You are a helpful AI assistant."},
        {"role": "user", "content": "What is RAG?"},
    ]
    reply = chat_with_history(conversation)
    conversation.append({"role": "assistant", "content": reply})
    conversation.append({"role": "user", "content": "What are the main components?"})
    reply2 = chat_with_history(conversation)
    print(reply2)

    print(chat_rest("Explain the difference between training and inference."))
