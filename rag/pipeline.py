# rag/pipeline.py: The complete RAG pipeline
from __future__ import annotations
import logging

from rag.loaders import DocumentLoader
from rag.chunkers import RecursiveChunker, chunk_documents
from rag.embedders import OllamaEmbedder, BaseEmbedder
from rag.vectorstore import VectorStore
from rag.retriever import Retriever
from rag.prompt_builder import PromptBuilder

logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    End-to-end RAG pipeline.
    Chains: load → chunk → embed → store → retrieve → prompt → generate.
    """

    def __init__(
        self,
        embedder: BaseEmbedder | None = None,
        collection_name: str = "rag_documents",
        persist_dir: str = "./chroma_db",
        top_k: int = 5,
        use_mmr: bool = False,
        prompt_template: str = "standard",
    ):
        self.embedder = embedder or OllamaEmbedder("nomic-embed-text")
        self.store = VectorStore(self.embedder, collection_name, persist_dir)
        self.retriever = Retriever(self.store, top_k=top_k, use_mmr=use_mmr)
        self.prompt_builder = PromptBuilder()
        self.loader = DocumentLoader()
        self.chunker = RecursiveChunker(chunk_size=512, overlap=50)
        self.prompt_template = prompt_template

    def index(self, path: str) -> int:
        """Index a file or directory. Returns number of chunks indexed."""
        from pathlib import Path
        p = Path(path)
        docs = self.loader.load_directory(p) if p.is_dir() else self.loader.load_file(p)
        chunks = chunk_documents(docs, self.chunker)
        self.store.add_chunks(chunks)
        return len(chunks)

    def query(
        self,
        question: str,
        llm_client,
        top_k: int | None = None,
        template: str | None = None,
    ) -> dict:
        """Full RAG query: retrieve → prompt → generate. Returns answer + sources.
        top_k / template are per-call overrides; the pipeline itself is not modified,
        so one shared instance can safely serve concurrent requests."""
        retrieved = self.retriever.retrieve(question, top_k=top_k)
        prompt = self.prompt_builder.build(
            query=question,
            retrieved_chunks=retrieved,
            template=template or self.prompt_template,
        )
        messages = prompt.to_messages()
        answer = llm_client.complete(
            prompt=messages[-1]["content"],
            history=messages[:-1],
        )
        return {
            "answer": answer,
            "sources": prompt.sources,
            "chunks_retrieved": len(retrieved),
            "top_score": retrieved[0]["score"] if retrieved else 0.0,
        }
