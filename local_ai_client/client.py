"""
local_ai_client.py — A production-ready Python client for local LLMs.
Works with Ollama, vLLM, LM Studio, or any OpenAI-compatible server.

Usage:
    from local_ai_client import LocalAIClient
    client = LocalAIClient(base_url="http://localhost:11434/v1", model="llama3.1:8b")
    response = client.complete("What is quantization?")
    for token in client.stream("Explain RAG step by step"):
        print(token, end="", flush=True)
"""
from __future__ import annotations

import logging
from typing import Generator, Iterator

from openai import OpenAI, APIConnectionError, APITimeoutError, APIStatusError
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LocalAIClient:
    """
    A reusable client for local OpenAI-compatible LLM servers.
    Handles timeouts, retries, streaming, and error classification.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:11434/v1",
        api_key: str = "local",
        model: str = "llama3.1:8b",
        system_prompt: str = "You are a helpful AI assistant. Be concise and accurate.",
        temperature: float = 0.3,
        max_tokens: int = 1024,
        timeout: float = 120.0,
    ):
        self.model = model
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self._client = OpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
            max_retries=0  # We handle retries ourselves via tenacity
        )

    def _build_messages(
        self, prompt: str, history: list[dict] | None = None
    ) -> list[dict]:
        """Build the messages list with system prompt and optional history."""
        messages = [{"role": "system", "content": self.system_prompt}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": prompt})
        return messages

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=20),
        retry=retry_if_exception_type((APIConnectionError, APITimeoutError)),
        reraise=True
    )
    def complete(
        self,
        prompt: str,
        history: list[dict] | None = None,
        **kwargs
    ) -> str:
        """
        Blocking completion. Returns the full response as a string.
        Automatically retries on connection errors and timeouts.
        Raises on model errors or after exhausting retries.
        """
        messages = self._build_messages(prompt, history)
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=kwargs.get("temperature", self.temperature),
                max_tokens=kwargs.get("max_tokens", self.max_tokens),
                stream=False,
            )
            content = response.choices[0].message.content or ""
            if not content.strip():
                logger.warning("Empty response from model %s", self.model)
            return content
        except APIStatusError as e:
            logger.error("API status error %s: %s", e.status_code, e.message)
            raise
        except APIConnectionError:
            logger.warning("Connection failed — is Ollama running? Retrying...")
            raise
        except APITimeoutError:
            logger.warning("Request timed out after %.1fs. Retrying...", self.timeout)
            raise

    def stream(
        self,
        prompt: str,
        history: list[dict] | None = None,
        **kwargs
    ) -> Generator[str, None, str]:
        """
        Streaming completion. Yields tokens as they're generated.
        Returns the full response string when the generator is exhausted.

        Usage:
            full_text = ""
            for token in client.stream("Your prompt"):
                print(token, end="", flush=True)
                full_text += token
        """
        messages = self._build_messages(prompt, history)
        full_response = ""
        with self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=kwargs.get("temperature", self.temperature),
            max_tokens=kwargs.get("max_tokens", self.max_tokens),
            stream=True,
        ) as stream_response:
            for chunk in stream_response:
                delta = chunk.choices[0].delta
                if delta.content:
                    full_response += delta.content
                    yield delta.content
        return full_response

    def health_check(self) -> bool:
        """Verify the LLM server is reachable and the model is available."""
        try:
            self.complete("Say OK", max_tokens=5)
            return True
        except Exception as e:
            logger.error("Health check failed: %s", e)
            return False


# ── Example usage ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Instantiate — point at Ollama
    client = LocalAIClient(
        base_url="http://localhost:11434/v1",
        model="llama3.1:8b",
        system_prompt="You are a concise technical assistant.",
        temperature=0.2,
    )

    # Health check
    if not client.health_check():
        print("Ollama is not reachable. Start it with: ollama serve")
        exit(1)

    # Blocking call
    print("=== Blocking ===")
    response = client.complete("What is the GGUF file format in one sentence?")
    print(response)

    # Streaming call
    print("\n=== Streaming ===")
    for token in client.stream("Explain quantization in three sentences."):
        print(token, end="", flush=True)
    print()

    # Multi-turn conversation
    print("\n=== Multi-turn ===")
    history = []
    for user_msg in ["What is RAG?", "What vector databases can I use locally?"]:
        print(f"User: {user_msg}")
        reply = client.complete(user_msg, history=history)
        history.append({"role": "user", "content": user_msg})
        history.append({"role": "assistant", "content": reply})
        print(f"Assistant: {reply}\n")
