# tests/test_vectorstore.py
"""
VectorStore against a temporary on-disk Chroma with a deterministic fake
embedder: no Ollama needed. Covers the empty-collection query guard,
clear() keeping cosine space, and query_mmr honoring the metadata filter.
"""
import pytest
from rag.chunkers import Chunk
from rag.embedders import BaseEmbedder
from rag.vectorstore import VectorStore

pytestmark = pytest.mark.unit


class FakeEmbedder(BaseEmbedder):
    """4-dim bag-of-keywords embedding: deterministic and offline."""
    KEYWORDS = ["refund", "shipping", "password", "other"]
    model = "fake"

    def embed(self, text):
        words = text.lower()
        vec = [1.0 if k in words else 0.0 for k in self.KEYWORDS]
        return vec if any(vec) else [0.0, 0.0, 0.0, 1.0]

    def embed_batch(self, texts):
        return [self.embed(t) for t in texts]

    @property
    def dimension(self):
        return 4


@pytest.fixture
def store(tmp_path):
    return VectorStore(FakeEmbedder(), collection_name="test_docs", persist_directory=str(tmp_path / "chroma"))


def _chunks():
    return [
        Chunk("Refund policy: refund within 30 days.", {"source": "policy.txt", "file_type": ".txt"}, 0),
        Chunk("Shipping takes 3-5 days.", {"source": "shipping.md", "file_type": ".md"}, 0),
        Chunk("Reset your password from settings.", {"source": "account.txt", "file_type": ".txt"}, 0),
    ]


def test_query_on_empty_collection_returns_empty_list(store):
    assert store.count() == 0
    assert store.query("refund") == []
    assert store.query_mmr("refund") == []


def test_clear_keeps_cosine_space(store):
    store.add_chunks(_chunks())
    assert store.count() == 3
    store.clear()
    assert store.count() == 0
    assert store._collection.metadata["hnsw:space"] == "cosine"
    # Still queryable after clear
    store.add_chunks(_chunks())
    assert store.query("refund", top_k=1)[0]["metadata"]["source"] == "policy.txt"


def test_query_mmr_honors_where_and_min_relevance(store):
    store.add_chunks(_chunks())
    results = store.query_mmr("refund", top_k=5, where={"file_type": ".md"})
    assert [r["metadata"]["source"] for r in results] == ["shipping.md"]
    # Only the refund chunk is similar to the query; the others are filtered out
    strict = store.query_mmr("refund", top_k=5, min_relevance=0.9)
    assert [r["metadata"]["source"] for r in strict] == ["policy.txt"]
