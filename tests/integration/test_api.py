# tests/integration/test_api.py
"""
Integration Tests (Module 11.09).

These run against a LIVE local endpoint: the FastAPI service from Module 06
(docker compose up -d, or uvicorn src.app.main:app) with Ollama behind it.
They are smoke tests: they verify the whole pipeline from request to
response is functional, not that the content is good.

    pytest -m integration        # every PR, self-hosted GPU runner
"""
import pytest, httpx, json, time

BASE_URL = "http://localhost:8000"
HEADERS = {"Authorization": "Bearer test-key-abc123", "Content-Type": "application/json"}

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def service_running():
    """Skip the module gracefully when the API service is not up."""
    deadline = time.time() + 10.0
    while time.time() < deadline:
        try:
            r = httpx.get(f"{BASE_URL}/v1/health", timeout=2.0)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(0.5)
    pytest.skip(f"API service not running at {BASE_URL}")


class TestChatEndpoint:
    def test_blocking_response(self, ollama_running, service_running):
        resp = httpx.post(f'{BASE_URL}/v1/chat/completions',
            json={'messages': [{'role': 'user', 'content': 'Say hello'}], 'max_tokens': 20},
            headers=HEADERS, timeout=60.0)
        assert resp.status_code == 200
        assert resp.json()['choices'][0]['message']['content']

    def test_streaming_response(self, ollama_running, service_running):
        chunks = []
        with httpx.stream('POST', f'{BASE_URL}/v1/chat/completions',
                          json={'messages': [{'role': 'user', 'content': 'Count to three'}],
                                'max_tokens': 30, 'stream': True},
                          headers=HEADERS, timeout=60.0) as resp:
            assert resp.status_code == 200
            assert resp.headers['content-type'].startswith('text/event-stream')
            for line in resp.iter_lines():
                if not line.startswith('data: '):
                    continue
                payload = line[len('data: '):]
                if payload.strip() == '[DONE]':
                    break
                chunks.append(json.loads(payload))
        assert chunks, 'No SSE chunks received'
        text = ''.join(
            (c['choices'][0].get('delta') or {}).get('content') or '' for c in chunks
        )
        assert text.strip()

    def test_response_is_openai_shaped(self, ollama_running, service_running):
        resp = httpx.post(f'{BASE_URL}/v1/chat/completions',
            json={'messages': [{'role': 'user', 'content': 'Say hello'}], 'max_tokens': 10},
            headers=HEADERS, timeout=60.0)
        body = resp.json()
        assert body['object'] == 'chat.completion'
        assert 'usage' in body and 'model' in body
        assert body['choices'][0]['message']['role'] == 'assistant'


class TestHealthAndModels:
    def test_health_check(self, service_running):
        resp = httpx.get(f'{BASE_URL}/v1/health', timeout=5.0)
        assert resp.status_code == 200
        assert resp.json()['status'] in ('ok', 'degraded')

    def test_health_reports_ollama_when_running(self, ollama_running, service_running):
        resp = httpx.get(f'{BASE_URL}/v1/health', timeout=5.0)
        assert resp.json()['ollama_reachable'] is True

    def test_models_list(self, ollama_running, service_running):
        resp = httpx.get(f'{BASE_URL}/v1/models', headers=HEADERS, timeout=10.0)
        assert resp.status_code == 200
        assert resp.json()['object'] == 'list'


class TestAuthAndValidation:
    def test_missing_auth_returns_401(self, service_running):
        resp = httpx.post(f'{BASE_URL}/v1/chat/completions',
            json={'messages': [{'role': 'user', 'content': 'Hi'}]}, timeout=5.0)
        assert resp.status_code == 401

    def test_wrong_key_returns_401_or_403(self, service_running):
        resp = httpx.post(f'{BASE_URL}/v1/chat/completions',
            json={'messages': [{'role': 'user', 'content': 'Hi'}]},
            headers={**HEADERS, 'Authorization': 'Bearer not-a-real-key'}, timeout=5.0)
        assert resp.status_code in (401, 403)

    def test_invalid_request_returns_422(self, service_running):
        resp = httpx.post(f'{BASE_URL}/v1/chat/completions',
            json={'messages': []}, headers=HEADERS, timeout=5.0)
        assert resp.status_code == 422
