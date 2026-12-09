# rag/embedders.py
from __future__ import annotations
from abc import ABC, abstractmethod
import logging

import httpx

logger = logging.getLogger(__name__)


class BaseEmbedder(ABC):
    """Abstract base: swap embedding backends without changing pipeline code."""

    @abstractmethod
    def embed(self, text: str) -> list[float]:
        """Embed a single string. Returns a list of floats (the vector)."""

    @abstractmethod
    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of strings. More efficient than calling embed() in a loop."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Vector dimensionality: must match the Chroma collection."""


class OllamaEmbedder(BaseEmbedder):
    """
    Embed using Ollama's embedding API.
    Recommended model: nomic-embed-text (768 dims, excellent quality, fast)
    Setup: ollama pull nomic-embed-text
    """

    MODELS = {
        "nomic-embed-text":    768,    # Best general-purpose local embedding
        "mxbai-embed-large":  1024,    # Higher quality, more VRAM
        "all-minilm":          384,    # Tiny and fast: good for low-resource
        "bge-m3":             1024,    # Multilingual, strong cross-lingual retrieval
    }

    def __init__(
        self,
        model: str = "nomic-embed-text",
        base_url: str = "http://localhost:11434",
    ):
        self.model = model
        self.base_url = base_url
        self._dimension = self.MODELS.get(model, 768)

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed(self, text: str) -> list[float]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch: calls Ollama once per text (no native batching yet)."""
        vectors = []
        for text in texts:
            resp = httpx.post(
                f"{self.base_url}/api/embeddings",
                json={"model": self.model, "prompt": text},
                timeout=30.0,
            )
            resp.raise_for_status()
            vectors.append(resp.json()["embedding"])
        return vectors


class SentenceTransformerEmbedder(BaseEmbedder):
    """
    Embed using sentence-transformers: runs fully offline, no Ollama needed.
    Install: pip install sentence-transformers
    Recommended: all-MiniLM-L6-v2 (384 dims, fast), or
    BAAI/bge-base-en-v1.5 (768 dims, better quality)
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError("pip install sentence-transformers")
        logger.info("Loading embedding model: %s", model_name)
        self._model = SentenceTransformer(model_name)
        self._dimension = self._model.get_sentence_embedding_dimension()
        logger.info("Embedding model loaded. Dimension: %d", self._dimension)

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed(self, text: str) -> list[float]:
        return self._model.encode(text, normalize_embeddings=True).tolist()

    def embed_batch(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        """Batch embedding: much faster than one-at-a-time."""
        vectors = self._model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 100,
        )
        return vectors.tolist()


# ── CRITICAL: use the same embedder for indexing AND querying ──────────────
# Mixing models breaks retrieval: the vector spaces are incompatible.
# Store the model name in your Chroma collection metadata so you always know.

# ── Usage ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Option 1: Ollama (recommended if Ollama is already running)
    # ollama pull nomic-embed-text  (run once)
    embedder = OllamaEmbedder(model="nomic-embed-text")

    # Option 2: sentence-transformers (fully offline, no Ollama needed)
    # embedder = SentenceTransformerEmbedder("BAAI/bge-base-en-v1.5")

    # Test
    vector = embedder.embed("What is retrieval-augmented generation?")
    print(f"Vector dimension: {len(vector)}")  # Should print 768

    # Batch embed (much faster than embedding one at a time)
    texts = ["RAG combines retrieval with generation", "GGUF is a model file format"]
    vectors = embedder.embed_batch(texts)
    print(f"Batch: {len(vectors)} vectors of dimension {len(vectors[0])}")
