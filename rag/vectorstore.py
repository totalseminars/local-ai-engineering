# rag/vectorstore.py
from __future__ import annotations
import logging
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

from rag.chunkers import Chunk
from rag.embedders import BaseEmbedder

logger = logging.getLogger(__name__)


class VectorStore:
    """
    Chroma-backed vector store for RAG.
    Handles collection creation, indexing, persistence, and querying.
    Install: pip install chromadb
    """

    def __init__(
        self,
        embedder: BaseEmbedder,
        collection_name: str = "rag_documents",
        persist_directory: str = "./chroma_db",
    ):
        self.embedder = embedder
        self.collection_name = collection_name
        self.persist_dir = Path(persist_directory)
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        # Persistent client: data survives restarts
        self._client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )

        # Get or create the collection
        self._collection = self._get_or_create_collection()
        logger.info(
            "VectorStore ready: '%s' (%d documents indexed)",
            collection_name, self._collection.count()
        )

    def _get_or_create_collection(self):
        """Collection with cosine space; used by __init__ and clear()."""
        return self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={
                "hnsw:space": "cosine",        # Cosine similarity (best for text)
                "embedding_model": getattr(self.embedder, "model", "custom"),
                "embedding_dimension": str(self.embedder.dimension),
            },
        )

    # ── Indexing ──────────────────────────────────────────────────────────
    def add_chunks(self, chunks: list[Chunk], batch_size: int = 50) -> None:
        """Embed and index a list of chunks. Skips already-indexed IDs."""
        if not chunks:
            logger.warning("No chunks to index.")
            return

        total = len(chunks)
        indexed = 0
        for i in range(0, total, batch_size):
            batch = chunks[i:i + batch_size]
            texts = [c.content for c in batch]
            ids = [self._chunk_id(c) for c in batch]

            # Skip chunks already in the collection (idempotent indexing)
            existing = set(self._collection.get(ids=ids)["ids"])
            new = [(t, i, c) for t, i, c in zip(texts, ids, batch) if i not in existing]
            if not new:
                continue
            new_texts, new_ids, new_chunks = zip(*new)

            # Embed the batch
            embeddings = self.embedder.embed_batch(list(new_texts))

            # Upsert into Chroma: keyed by chunk id, so re-indexing the same file after an
            # edit overwrites the stale vector instead of raising a duplicate-id error.
            self._collection.upsert(
                ids=list(new_ids),
                embeddings=embeddings,
                documents=list(new_texts),
                metadatas=[c.metadata for c in new_chunks],
            )
            indexed += len(new_ids)
            logger.info("Indexed %d/%d chunks", i + len(batch), total)

        logger.info("Indexing complete. Total indexed: %d new chunks", indexed)

    def count(self) -> int:
        """Total chunks in the collection."""
        return self._collection.count()

    def clear(self) -> None:
        """Delete all documents from the collection."""
        self._client.delete_collection(self.collection_name)
        self._collection = self._get_or_create_collection()   # keeps cosine metadata
        logger.info("Collection cleared.")

    # ── Querying ──────────────────────────────────────────────────────────
    def query(
        self,
        query_text: str,
        top_k: int = 5,
        where: dict | None = None,          # Metadata filter
        min_relevance: float = 0.0,         # Minimum cosine similarity threshold
    ) -> list[dict]:
        """
        Similarity search. Returns top_k most relevant chunks.
        Each result: {content, metadata, score, id}
        """
        n_results = min(top_k, self._collection.count())
        if n_results == 0:
            return []                       # Empty collection: Chroma rejects n_results=0
        query_vector = self.embedder.embed(query_text)
        results = self._collection.query(
            query_embeddings=[query_vector],
            n_results=n_results,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        # Convert Chroma distance (lower = better) to similarity score (higher = better)
        chunks = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            score = 1.0 - dist  # Cosine distance to similarity
            if score >= min_relevance:
                chunks.append({"content": doc, "metadata": meta, "score": score})

        return sorted(chunks, key=lambda x: x["score"], reverse=True)

    def query_mmr(
        self,
        query_text: str,
        top_k: int = 5,
        fetch_k: int = 20,
        diversity: float = 0.5,
        where: dict | None = None,
        min_relevance: float = 0.0,
    ) -> list[dict]:
        """
        Maximal Marginal Relevance: balances relevance with diversity.
        Prevents returning 5 nearly-identical chunks about the same sentence.
        diversity: 0.0 = pure relevance, 1.0 = pure diversity. 0.5 is a good default.
        """
        # Fetch more candidates than needed
        candidates = self.query(query_text, top_k=fetch_k,
                                where=where, min_relevance=min_relevance)
        if not candidates:
            return []

        selected = [candidates[0]]
        remaining = candidates[1:]

        while len(selected) < top_k and remaining:
            mmr_scores = []
            for candidate in remaining:
                # Relevance to query
                relevance = candidate["score"]
                # Maximum similarity to already-selected chunks
                max_sim = max(
                    self._text_similarity(candidate["content"], s["content"])
                    for s in selected
                )
                # MMR score = relevance - diversity_penalty * max_redundancy
                mmr = (1 - diversity) * relevance - diversity * max_sim
                mmr_scores.append(mmr)
            best_idx = mmr_scores.index(max(mmr_scores))
            selected.append(remaining.pop(best_idx))

        return selected

    # ── Helpers ───────────────────────────────────────────────────────────
    def _chunk_id(self, chunk: Chunk) -> str:
        """Stable, unique ID for a chunk based on source + index."""
        source = chunk.metadata.get("source", "unknown")
        return f"{source}::chunk::{chunk.chunk_index}"

    def _text_similarity(self, a: str, b: str) -> float:
        """Simple word-overlap similarity for MMR diversity calculation."""
        words_a = set(a.lower().split())
        words_b = set(b.lower().split())
        if not words_a or not words_b:
            return 0.0
        return len(words_a & words_b) / len(words_a | words_b)
