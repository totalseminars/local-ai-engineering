# tests/test_chunkers.py
"""
Chunker edge cases: every chunker must terminate and handle empty input.
A chunker that loops forever hangs the whole indexing job.
"""
import pytest
from rag.loaders import Document
from rag.chunkers import FixedSizeChunker, SentenceChunker, RecursiveChunker, chunk_documents

pytestmark = pytest.mark.unit


def test_fixed_size_chunker_terminates_with_overlap():
    text = "abcdefghij" * 10                  # 100 chars
    chunks = FixedSizeChunker(chunk_size=30, overlap=10).chunk(Document(text, {"source": "a"}))
    assert chunks
    assert chunks[-1].content.endswith("j")   # last chunk reaches the end of the text
    assert all(c.total_chunks == len(chunks) for c in chunks)
    # Consecutive chunks share the overlap
    assert chunks[0].content[-10:] == chunks[1].content[:10]


def test_fixed_size_chunker_exact_multiple_terminates():
    text = "x" * 60
    chunks = FixedSizeChunker(chunk_size=20, overlap=5).chunk(Document(text, {}))
    assert len(chunks) >= 3
    assert "".join(c.content for c in chunks).count("x") >= 60


def test_fixed_size_chunker_short_text_is_single_chunk():
    chunks = FixedSizeChunker(chunk_size=1000, overlap=100).chunk(Document("short", {}))
    assert [c.content for c in chunks] == ["short"]


def test_sentence_chunker_overlap_ge_group_size_terminates():
    text = "One. Two. Three. Four. Five. Six."
    chunks = SentenceChunker(sentences_per_chunk=2, overlap_sentences=2).chunk(Document(text, {}))
    assert chunks
    joined = " ".join(c.content for c in chunks)
    for s in ["One.", "Two.", "Six."]:
        assert s in joined


def test_sentence_chunker_normal_overlap():
    text = "One. Two. Three. Four. Five."
    chunks = SentenceChunker(sentences_per_chunk=2, overlap_sentences=1).chunk(Document(text, {}))
    assert chunks[0].content == "One. Two."
    assert chunks[1].content == "Two. Three."


def test_chunk_documents_empty_corpus_does_not_divide_by_zero():
    assert chunk_documents([], RecursiveChunker(chunk_size=100, overlap=10)) == []
    assert chunk_documents([Document("   ", {})]) == []
