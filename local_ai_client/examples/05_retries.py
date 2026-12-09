"""Episode 5.07 - Error Handling, Retries & Timeouts."""
import httpx
import ollama
import logging
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
    before_sleep_log
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ── Custom exceptions for clear error classification ───────────────────────
class LLMError(Exception):
    """Base exception for LLM call failures."""


class LLMTimeoutError(LLMError):
    """LLM call timed out."""


class LLMUnavailableError(LLMError):
    """LLM server is unavailable or overloaded — worth retrying."""


class LLMModelNotFoundError(LLMError):
    """Requested model is not available — do not retry."""


class LLMEmptyResponseError(LLMError):
    """Model returned an empty response — may be worth retrying."""


# ── Retry decorator: exponential backoff, max 3 attempts ──────────────────
@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    retry=retry_if_exception_type((LLMUnavailableError, LLMEmptyResponseError)),
    before_sleep=before_sleep_log(logger, logging.WARNING),
    reraise=True
)
def call_llm_with_retry(
    prompt: str,
    model: str = "llama3.1:8b",
    system: str = "",
    timeout: float = 120.0
) -> str:
    """
    Call a local LLM with timeout, error handling, and automatic retry.
    Retries on transient failures (server busy, empty response).
    Does not retry on model-not-found or request errors.
    """
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    try:
        response = httpx.post(
            "http://localhost:11434/api/chat",
            json={"model": model, "messages": messages, "stream": False},
            timeout=httpx.Timeout(
                connect=5.0,      # Fast failure if Ollama isn't running
                read=timeout,     # Generous read timeout for generation
                write=10.0,
                pool=5.0
            )
        )
        # Handle HTTP error codes
        if response.status_code == 404:
            raise LLMModelNotFoundError(
                f"Model '{model}' not found. Run: ollama pull {model}"
            )
        if response.status_code in (503, 429):
            raise LLMUnavailableError(
                f"Ollama server busy (HTTP {response.status_code}). Will retry."
            )
        response.raise_for_status()
        content = response.json().get("message", {}).get("content", "").strip()
        # Validate response is non-empty
        if not content:
            raise LLMEmptyResponseError("Model returned an empty response. Will retry.")
        return content
    except httpx.ConnectError as e:
        raise LLMUnavailableError(
            "Cannot connect to Ollama. Is it running? Try: ollama serve"
        ) from e
    except httpx.ReadTimeout as e:
        raise LLMTimeoutError(
            f"LLM call timed out after {timeout}s. "
            "Try a smaller model or increase timeout."
        ) from e
    except httpx.HTTPStatusError as e:
        raise LLMError(f"HTTP error: {e.response.status_code}") from e


# ── Safe wrapper: catches all exceptions, returns a fallback ───────────────
def safe_llm_call(
    prompt: str,
    model: str = "llama3.1:8b",
    fallback: str = "I'm sorry, I was unable to generate a response at this time.",
    **kwargs
) -> tuple[str, Exception | None]:
    """
    Always returns a result — either the LLM response or a fallback.
    Returns (response, None) on success, (fallback, exception) on failure.
    """
    try:
        result = call_llm_with_retry(prompt, model=model, **kwargs)
        return result, None
    except LLMModelNotFoundError as e:
        logger.error("Model not found: %s", e)
        return fallback, e
    except LLMTimeoutError as e:
        logger.error("Timeout: %s", e)
        return fallback, e
    except LLMError as e:
        logger.error("LLM error after retries: %s", e)
        return fallback, e


# ── Usage ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    response, error = safe_llm_call(
        prompt="Explain the GGUF file format in two sentences.",
        model="llama3.1:8b",
        timeout=60.0
    )
    if error:
        print(f"Fell back to default response. Error: {error}")
    else:
        print(response)
