# tests/test_mocking.py
"""
Mocking LLM Calls: Fixture Library (Module 11.04).

You are testing your code, not the model. These tests exercise the fixture
library itself (make_openai_mock, make_sequence_mock, mock_llm_call,
register_fixture) so every other unit test can rely on it.
"""
import pytest
from unittest.mock import MagicMock
from openai import OpenAI
import httpx

from tests.conftest import (
    RESPONSE_FIXTURES,
    make_openai_mock,
    make_sequence_mock,
    mock_llm_call,
    register_fixture,
)

pytestmark = pytest.mark.unit


class FakeClient:
    """Stand-in for LocalAIClient: only the `complete` method matters here."""

    def complete(self, prompt: str, **kwargs) -> str:
        raise RuntimeError('Real LLM call attempted inside a unit test!')


def _content(mock: MagicMock, prompt: str = 'hi', **kwargs) -> str:
    return mock.chat.completions.create(
        model='llama3.1:8b',
        messages=[{'role': 'user', 'content': prompt}],
        **kwargs,
    ).choices[0].message.content


def test_fixture_library_covers_edge_cases():
    # Not just happy-path responses: verbose, uppercase, fenced JSON, refusal
    for key in ['billing', 'billing_verbose', 'billing_upper', 'json_fences',
                'rag_no_info', 'refusal', 'agent_tool', 'agent_final']:
        assert key in RESPONSE_FIXTURES, f'Missing fixture: {key}'


def test_make_openai_mock_blocking_returns_content():
    mock = make_openai_mock(RESPONSE_FIXTURES['billing'])
    assert _content(mock, 'My invoice is wrong') == 'billing'
    mock.chat.completions.create.assert_called_once()


def test_make_openai_mock_is_spec_of_openai():
    mock = make_openai_mock('x')
    assert isinstance(mock, OpenAI)
    with pytest.raises(AttributeError):
        mock.not_a_real_attribute  # spec=OpenAI rejects unknown attributes


def test_make_openai_mock_streaming_yields_chunks():
    mock = make_openai_mock('Hello world')
    stream = mock.chat.completions.create(
        model='llama3.1:8b', messages=[{'role': 'user', 'content': 'hi'}], stream=True
    )
    tokens = [c.choices[0].delta.content for c in stream if c.choices[0].delta.content]
    assert ''.join(tokens).strip() == 'Hello world'


def test_make_sequence_mock_returns_successive_responses():
    mock = make_sequence_mock([RESPONSE_FIXTURES['agent_tool'], RESPONSE_FIXTURES['agent_final']])
    first = _content(mock)
    second = _content(mock)
    assert first.startswith('Thought: Calculate.')
    assert 'Final Answer: 12.' in second
    assert mock.chat.completions.create.call_count == 2


def test_make_sequence_mock_exhausts():
    mock = make_sequence_mock(['only one'])
    _content(mock)
    with pytest.raises(StopIteration):
        _content(mock)


def test_mock_llm_call_intercepts_and_restores():
    client = FakeClient()
    original = client.complete
    with mock_llm_call(client):
        assert client.complete('billing') == 'billing'
        assert client.complete('rag_no_info') == 'I don\'t have info about that.'
    assert client.complete == original       # real method is back
    with pytest.raises(RuntimeError):
        client.complete('billing')


def test_mock_llm_call_unknown_prompt_raises_keyerror():
    client = FakeClient()
    with mock_llm_call(client):
        with pytest.raises(KeyError):
            client.complete('a prompt with no fixture')


def test_mock_llm_call_accepts_custom_table():
    client = FakeClient()
    with mock_llm_call(client, {'ping': 'pong'}):
        assert client.complete('ping') == 'pong'


def test_register_fixture_adds_at_runtime():
    register_fixture('runtime_case', 'account')
    try:
        assert RESPONSE_FIXTURES['runtime_case'] == 'account'
        mock = make_openai_mock(RESPONSE_FIXTURES['runtime_case'])
        assert _content(mock) == 'account'
    finally:
        RESPONSE_FIXTURES.pop('runtime_case', None)


def test_openai_mock_fixture_resolves_keys(openai_mock):
    mock = openai_mock('json_clean')
    assert _content(mock) == '{"name":"Alice","category":"billing"}'


def test_sequence_mock_fixture_resolves_keys(sequence_mock):
    mock = sequence_mock(['agent_tool', 'agent_final'])
    assert 'Action: calculator' in _content(mock)
    assert 'Final Answer' in _content(mock)


def test_unit_tests_make_no_network_calls(monkeypatch):
    def _boom(*args, **kwargs):
        raise AssertionError('Network call in a unit test!')
    monkeypatch.setattr(httpx, 'post', _boom)
    monkeypatch.setattr(httpx, 'get', _boom)
    mock = make_openai_mock('billing')
    assert _content(mock) == 'billing'
