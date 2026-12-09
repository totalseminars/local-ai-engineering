# tests/test_rag_route.py
"""
/v1/rag/* routes with the pipeline mocked: no Ollama or Chroma.
Checks that per-request options are passed through (not written onto the
shared pipeline) and that /rag/index stays inside the configured docs root.
"""
import pytest
from unittest.mock import MagicMock
from fastapi.testclient import TestClient

from src.app.main import app
from src.app.config import Settings, get_settings
from src.app.routes import rag as rag_route

pytestmark = pytest.mark.unit


@pytest.fixture
def fake_pipeline(monkeypatch):
    pipeline = MagicMock()
    pipeline.retriever.top_k = 5
    pipeline.prompt_template = "standard"
    pipeline.query.return_value = {
        "answer": "Refunds within 30 days.", "sources": ["policy.txt"],
        "chunks_retrieved": 1, "top_score": 0.9,
    }
    pipeline.index.return_value = 3
    pipeline.store.count.return_value = 3
    monkeypatch.setattr(rag_route, "_rag_pipeline", pipeline)
    return pipeline


@pytest.fixture
def client(tmp_path):
    docs_root = tmp_path / "kb"
    docs_root.mkdir()
    (docs_root / "sub").mkdir()
    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None, rag_docs_root=str(docs_root))
    with TestClient(app) as c:
        c.docs_root = docs_root
        yield c
    app.dependency_overrides.clear()


def test_rag_chat_passes_options_without_mutating_pipeline(client, fake_pipeline):
    r = client.post("/v1/rag/chat", json={"question": "Refund policy?", "top_k": 2, "template": "citation"})
    assert r.status_code == 200, r.text
    assert r.json()["answer"] == "Refunds within 30 days."
    kwargs = fake_pipeline.query.call_args.kwargs
    assert kwargs["top_k"] == 2 and kwargs["template"] == "citation"
    # Shared state untouched
    assert fake_pipeline.retriever.top_k == 5
    assert fake_pipeline.prompt_template == "standard"


def test_rag_index_defaults_to_docs_root(client, fake_pipeline):
    r = client.post("/v1/rag/index")
    assert r.status_code == 200, r.text
    assert r.json() == {"indexed_chunks": 3, "total_in_store": 3}
    assert fake_pipeline.index.call_args.args[0] == str(client.docs_root.resolve())


def test_rag_index_allows_subdirectory(client, fake_pipeline):
    r = client.post("/v1/rag/index", params={"directory": "sub"})
    assert r.status_code == 200, r.text
    assert fake_pipeline.index.call_args.args[0] == str((client.docs_root / "sub").resolve())


@pytest.mark.parametrize("bad", ["/etc", "../", "../../secrets"])
def test_rag_index_rejects_paths_outside_docs_root(client, fake_pipeline, bad):
    r = client.post("/v1/rag/index", params={"directory": bad})
    assert r.status_code == 400
    fake_pipeline.index.assert_not_called()


def test_rag_index_missing_directory_404(client, fake_pipeline):
    r = client.post("/v1/rag/index", params={"directory": "nope"})
    assert r.status_code == 404
    fake_pipeline.index.assert_not_called()
