# rag/retriever.py
from __future__ import annotations
import logging

from rag.vectorstore import VectorStore

logger = logging.getLogger(__name__)


class Retriever:
    """
    Retrieval layer: wraps VectorStore with tunable search parameters.
    Responsible for finding the right chunks for a given query.
    """

    def __init__(
        self,
        store: VectorStore,
        top_k: int = 5,
        use_mmr: bool = False,
        mmr_diversity: float = 0.5,
        mmr_fetch_k: int = 20,
        min_relevance: float = 0.3,     # Reject chunks below 30% similarity
        metadata_filter: dict | None = None,
    ):
        self.store = store
        self.top_k = top_k
        self.use_mmr = use_mmr
        self.mmr_diversity = mmr_diversity
        self.mmr_fetch_k = mmr_fetch_k
        self.min_relevance = min_relevance
        self.metadata_filter = metadata_filter

    def retrieve(self, query: str, top_k: int | None = None) -> list[dict]:
        """Retrieve the most relevant chunks for a query.
        top_k overrides the configured default for this call only."""
        logger.debug("Retrieving for: %s", query[:80])
        top_k = top_k or self.top_k

        if self.use_mmr:
            results = self.store.query_mmr(
                query_text=query,
                top_k=top_k,
                fetch_k=self.mmr_fetch_k,
                diversity=self.mmr_diversity,
                where=self.metadata_filter,
                min_relevance=self.min_relevance,
            )
        else:
            results = self.store.query(
                query_text=query,
                top_k=top_k,
                where=self.metadata_filter,
                min_relevance=self.min_relevance,
            )

        logger.debug("Retrieved %d chunks (top score: %.3f)",
                     len(results), results[0]["score"] if results else 0)
        return results


# ── Retrieval tuning guide ─────────────────────────────────────────────────
# top_k: How many chunks to retrieve
#    Start with 5. Too few = missing info. Too many = dilutes prompt, slower.
#    For large documents or broad queries, try 7-10.
#    For precise factual queries, 3-5 is often better.
# use_mmr: Maximal Marginal Relevance
#    Use when: documents have lots of repeated or similar content.
#    Prevents returning 5 chunks that all say the same thing.
#    Slight quality cost vs pure similarity. Enable if you see redundant results.
# min_relevance: Minimum similarity score (0.0 - 1.0)
#    Cosine similarity: 0.0 = unrelated, 1.0 = identical
#    0.3 is a reasonable floor. Below this, the chunk is probably irrelevant.
#    If RAG returns garbage, raise min_relevance. If it returns nothing, lower it.
#    Log scores during development to calibrate this for your specific content.
# metadata_filter: Restrict retrieval to a subset of the index
# Examples:
retriever_all = Retriever(store=None)   # Search all documents
retriever_pdf_only = Retriever(
    store=None,
    metadata_filter={"file_type": ".pdf"},    # Only PDFs
)
retriever_category = Retriever(
    store=None,
    metadata_filter={"category": "refunds"},   # Only refund policy chunks
)


# ── Debugging retrieval quality ────────────────────────────────────────────
def debug_retrieval(retriever: Retriever, query: str) -> None:
    """Print retrieved chunks with scores: invaluable during development."""
    results = retriever.retrieve(query)
    print(f"\nQuery: {query}")
    print(f"Retrieved {len(results)} chunks:\n")
    for i, r in enumerate(results):
        print(f"[{i+1}] Score: {r['score']:.3f} | Source: {r['metadata'].get('source', '?')}")
        print(f"     {r['content'][:200]}...")
        print()
