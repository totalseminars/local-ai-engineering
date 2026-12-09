# tests/conftest.py
"""
Shared test fixtures for the local-ai-engineering test suite (Module 11.04).

Mocking LLM calls is what makes the unit test suite fast and deterministic:
live LLM calls are slow, expensive, and non-deterministic. Everything here is
opt-in (autouse=False): a test asks for the fixture it needs.

    pytest -m unit         → fast, no GPU, every commit
    pytest -m integration  → needs Ollama, every PR
    pytest -m eval         → LLM-as-judge + regression gate, nightly
"""
import contextlib
import pytest
from unittest.mock import MagicMock
from openai import OpenAI
import httpx

# ── Fixture library ────────────────────────────────────────────────────────────
# Hand-crafted "ideal" responses for the scenarios we want to test.
# Includes edge cases (verbose, uppercase, code fences, refusals): not just
# perfect responses. This is also documentation: it shows every response shape
# the application code was designed to handle.
RESPONSE_FIXTURES = {
    'billing':         'billing',
    'billing_verbose': 'Based on context, this is a billing inquiry.',
    'billing_upper':   'BILLING',
    'technical':       'technical',
    'json_clean':      '{"name":"Alice","category":"billing"}',
    'json_fences':     '```json\n{"name":"Bob"}\n```',
    'json_full':       '{"name":"Carol","category":"technical","priority":"high"}',
    'rag_grounded':    'Refunds within 30 days [Source: policy.pdf].',
    'rag_no_info':     'I don\'t have info about that.',
    'refusal':         'I\'m sorry, but I can\'t help with that request.',
    'agent_tool':      'Thought: Calculate.\nAction: calculator({"expression":"sqrt(144)"})',
    'agent_final':     'Thought: Done.\nFinal Answer: 12.',
}


def register_fixture(name: str, content: str) -> None:
    """Add a fixture at runtime (useful for parameterized tests that generate fixtures)."""
    RESPONSE_FIXTURES[name] = content


def _make_chat_response(content: str) -> MagicMock:
    """A MagicMock shaped like an OpenAI ChatCompletion (blocking interface)."""
    response = MagicMock()
    response.choices[0].message.content = content
    response.choices[0].finish_reason = 'stop'
    response.choices[0].message.tool_calls = None
    response.usage.prompt_tokens = 0
    response.usage.completion_tokens = len(content.split())
    return response


def _make_stream(content: str):
    """A generator of MagicMock chunks shaped like OpenAI streaming deltas."""
    for token in content.split(' '):
        chunk = MagicMock()
        chunk.choices[0].delta.content = token + ' '
        chunk.choices[0].finish_reason = None
        yield chunk
    final = MagicMock()
    final.choices[0].delta.content = None
    final.choices[0].finish_reason = 'stop'
    yield final


def make_openai_mock(content: str) -> MagicMock:
    """
    An OpenAI client mock whose chat.completions.create() returns `content`.
    Handles both the blocking interface (returns a completion object) and the
    streaming interface (stream=True returns an iterator of chunks).
    """
    mock = MagicMock(spec=OpenAI)
    blocking = _make_chat_response(content)

    def _create(*args, **kwargs):
        if kwargs.get('stream'):
            return _make_stream(content)
        return blocking

    mock.chat.completions.create.side_effect = _create
    mock.chat.completions.create.return_value = blocking
    return mock


def make_sequence_mock(responses: list[str]) -> MagicMock:
    """
    Returns a different response on each successive call.
    Use for multi-turn conversations and agent loops.
    """
    mock = MagicMock(spec=OpenAI)
    mock.chat.completions.create.side_effect = [
        _make_chat_response(r) for r in responses
    ]
    return mock


@contextlib.contextmanager
def mock_llm_call(client, fixtures: dict | None = None):
    """
    Context manager: replace `client.complete` with a lookup into
    RESPONSE_FIXTURES for the duration of the block, then restore it.
    Application code runs unmodified; only the LLM call is intercepted.
    """
    table = fixtures if fixtures is not None else RESPONSE_FIXTURES
    had_instance_attr = 'complete' in vars(client)
    original = client.complete

    def _fake_complete(prompt, *args, **kwargs):
        if prompt in table:
            return table[prompt]
        raise KeyError(f'No fixture registered for prompt: {prompt!r}')

    client.complete = _fake_complete
    try:
        yield client
    finally:
        if had_instance_attr:
            client.complete = original
        else:
            del client.complete          # fall back to the class method


# ── pytest fixtures (opt-in per test) ─────────────────────────────────────────
@pytest.fixture
def response_fixtures() -> dict:
    return RESPONSE_FIXTURES


@pytest.fixture
def openai_mock():
    """Factory fixture: openai_mock('billing') → mocked OpenAI client."""
    def _factory(key_or_content: str) -> MagicMock:
        content = RESPONSE_FIXTURES.get(key_or_content, key_or_content)
        return make_openai_mock(content)
    return _factory


@pytest.fixture
def sequence_mock():
    """Factory fixture: sequence_mock(['agent_tool', 'agent_final'])."""
    def _factory(keys_or_contents: list[str]) -> MagicMock:
        contents = [RESPONSE_FIXTURES.get(k, k) for k in keys_or_contents]
        return make_sequence_mock(contents)
    return _factory


@pytest.fixture
def ollama_running():
    """Skip integration tests gracefully when Ollama is not available."""
    try:
        httpx.get('http://localhost:11434/api/tags', timeout=2.0)
    except Exception:
        pytest.skip('Ollama not running')
