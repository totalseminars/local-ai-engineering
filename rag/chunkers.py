# rag/chunkers.py
from __future__ import annotations
from dataclasses import dataclass, field
import re

from rag.loaders import Document


@dataclass
class Chunk:
    """A chunk of text ready for embedding, with full metadata lineage."""
    content: str
    metadata: dict = field(default_factory=dict)
    chunk_index: int = 0
    total_chunks: int = 0

    @property
    def token_estimate(self) -> int:
        """Rough token estimate: ~0.75 tokens per word for English."""
        return int(len(self.content.split()) / 0.75)


class FixedSizeChunker:
    """
    Split text into fixed-size chunks by character count.
    Simple, predictable, but ignores natural text boundaries.
    Good for: highly structured content, code, logs.
    """

    def __init__(self, chunk_size: int = 1000, overlap: int = 100):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, doc: Document) -> list[Chunk]:
        text = doc.content
        chunks = []
        start = 0
        idx = 0
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(Chunk(
                    content=chunk_text,
                    metadata={**doc.metadata, "chunk_index": idx},
                    chunk_index=idx,
                ))
                idx += 1
            if end >= len(text):
                break                       # last chunk emitted: stop
            start = end - self.overlap      # step back by the overlap for the next chunk
        for chunk in chunks:
            chunk.total_chunks = len(chunks)
        return chunks


class RecursiveChunker:
    """
    Split on natural text boundaries in priority order:
    paragraphs -> sentences -> words -> characters.
    This is the recommended default for most RAG use cases.
    Produces semantically coherent chunks that read naturally.
    """

    SEPARATORS = [
        "\n\n\n",   # Major section breaks
        "\n\n",     # Paragraphs
        "\n",       # Line breaks
        ". ",       # Sentences
        "! ",
        "? ",
        "; ",
        ", ",
        " ",        # Words
        "",         # Characters (last resort)
    ]

    def __init__(self, chunk_size: int = 512, overlap: int = 50):
        """
        chunk_size: target size in characters (~512 chars ≈ ~128 tokens ≈ ~80 words)
        overlap: characters shared between adjacent chunks
        For token-based sizing: 512 chars ≈ 128 tokens. For 512-token chunks, use ~2000 chars.
        """
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, doc: Document) -> list[Chunk]:
        raw_chunks = self._split(doc.content, self.SEPARATORS)
        result = []
        for i, text in enumerate(raw_chunks):
            if text.strip():
                result.append(Chunk(
                    content=text.strip(),
                    metadata={**doc.metadata, "chunk_index": i},
                    chunk_index=i,
                    total_chunks=len(raw_chunks),
                ))
        return result

    def _split(self, text: str, separators: list[str]) -> list[str]:
        """Recursively split on the best available separator."""
        if not text:
            return []
        if len(text) <= self.chunk_size:
            return [text]
        separator = separators[0] if separators else ""
        splits = text.split(separator) if separator else list(text)
        chunks, current = [], ""
        for split in splits:
            piece = (current + separator + split) if current else split
            if len(piece) <= self.chunk_size:
                current = piece
            else:
                if current:
                    chunks.append(current)
                    # Overlap: carry end of current into next
                    overlap_text = current[-self.overlap:] if self.overlap else ""
                    current = overlap_text + (separator if overlap_text else "") + split
                else:
                    # Single piece too large: recurse with next separator
                    if len(separators) > 1:
                        chunks.extend(self._split(split, separators[1:]))
                    else:
                        chunks.append(split)
                    current = ""
        if current:
            chunks.append(current)
        return chunks


class SentenceChunker:
    """
    Chunk by sentence count: groups N sentences per chunk.
    Good for: QA datasets, short factual documents, FAQs.
    """

    def __init__(self, sentences_per_chunk: int = 5, overlap_sentences: int = 1):
        self.n = sentences_per_chunk
        # Overlap must be smaller than the group size or the window never advances
        self.overlap = min(overlap_sentences, sentences_per_chunk - 1)

    def chunk(self, doc: Document) -> list[Chunk]:
        sentences = re.split(r'(?<=[.!?])\s+', doc.content.strip())
        sentences = [s.strip() for s in sentences if s.strip()]
        chunks = []
        i = 0
        while i < len(sentences):
            group = sentences[i:i + self.n]
            chunks.append(Chunk(
                content=" ".join(group),
                metadata={**doc.metadata, "chunk_index": len(chunks)},
                chunk_index=len(chunks),
            ))
            i += self.n - self.overlap
        for chunk in chunks:
            chunk.total_chunks = len(chunks)
        return chunks


# ── Batch chunking helper ──────────────────────────────────────────────────
def chunk_documents(
    docs: list[Document],
    chunker: RecursiveChunker | FixedSizeChunker | SentenceChunker | None = None
) -> list[Chunk]:
    """Chunk a list of documents. Defaults to RecursiveChunker."""
    if chunker is None:
        chunker = RecursiveChunker(chunk_size=512, overlap=50)
    chunks = []
    for doc in docs:
        chunks.extend(chunker.chunk(doc))
    print(f"Chunked {len(docs)} documents into {len(chunks)} chunks")
    if chunks:
        print(f"Avg chunk size: {sum(len(c.content) for c in chunks) // len(chunks)} chars")
    return chunks


# ── Chunking strategy guide ────────────────────────────────────────────────
# RecursiveChunker(512, 50)  : DEFAULT. General purpose. Most documents.
# FixedSizeChunker(1000, 100): Code, logs, structured data.
# SentenceChunker(5, 1)      : FAQs, QA pairs, short factual content.
# Larger chunks (1000-2000 chars): better context, less precise retrieval.
# Smaller chunks (200-400 chars): more precise, less context. Risk of fragmentation.
