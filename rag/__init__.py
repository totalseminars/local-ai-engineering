"""Chapter 7 — Building a RAG Pipeline.

Modules:
    loaders        - Document / DocumentLoader (7.02)
    chunkers       - Chunk, FixedSizeChunker, RecursiveChunker, SentenceChunker (7.03)
    embedders      - BaseEmbedder, OllamaEmbedder, SentenceTransformerEmbedder (7.04)
    vectorstore    - VectorStore (Chroma) (7.05)
    retriever      - Retriever (7.06)
    prompt_builder - RAGPrompt, PromptBuilder (7.07)
    pipeline       - RAGPipeline (7.08)
    evaluation     - RAGEvaluator (7.08)
"""
from __future__ import annotations

from rag.loaders import Document, DocumentLoader
from rag.chunkers import (
    Chunk,
    FixedSizeChunker,
    RecursiveChunker,
    SentenceChunker,
    chunk_documents,
)
from rag.prompt_builder import PromptBuilder, RAGPrompt

# Heavier modules (httpx, chromadb) are imported lazily so that importing the
# package does not require Ollama or Chroma to be installed.
_LAZY = {
    "BaseEmbedder": "rag.embedders",
    "OllamaEmbedder": "rag.embedders",
    "SentenceTransformerEmbedder": "rag.embedders",
    "VectorStore": "rag.vectorstore",
    "Retriever": "rag.retriever",
    "debug_retrieval": "rag.retriever",
    "RAGPipeline": "rag.pipeline",
    "RAGEvaluator": "rag.evaluation",
}


def __getattr__(name: str):
    module_name = _LAZY.get(name)
    if module_name is None:
        raise AttributeError(f"module 'rag' has no attribute '{name}'")
    import importlib
    return getattr(importlib.import_module(module_name), name)


__all__ = [
    "Document",
    "DocumentLoader",
    "Chunk",
    "FixedSizeChunker",
    "RecursiveChunker",
    "SentenceChunker",
    "chunk_documents",
    "PromptBuilder",
    "RAGPrompt",
    *_LAZY.keys(),
]
