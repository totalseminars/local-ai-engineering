# tests/test_rag.py
"""
Testing RAG: Loading, Chunking, Grounding (Module 11.05).

Three failure modes: bad loading, poor retrieval, ungrounded generation.
Test each stage independently before testing the pipeline as a whole.
The grounding test is the most important: verify the answer references the
retrieved context, not the LLM's training data.
"""
import pytest, tempfile
from unittest.mock import MagicMock
from rag.loaders import DocumentLoader, Document
from rag.chunkers import RecursiveChunker
from rag.prompt_builder import PromptBuilder
from rag.pipeline import RAGPipeline

pytestmark = pytest.mark.unit


# ── Fixtures ───────────────────────────────────────────────────────────────────
@pytest.fixture
def mock_llm():
    """LocalAIClient stand-in: `complete()` returns whatever the test sets."""
    llm = MagicMock()
    llm.complete.return_value = ''
    return llm


@pytest.fixture
def pipeline():
    """
    A RAGPipeline with the embedder / vector store replaced by mocks so no
    Ollama or Chroma is needed. Only the retriever is mocked: the real
    PromptBuilder runs, so grounding tests exercise the real prompt path.
    """
    p = RAGPipeline.__new__(RAGPipeline)   # skip __init__: it connects to Ollama + Chroma
    p.embedder = MagicMock()
    p.store = MagicMock()
    p.retriever = MagicMock()
    p.prompt_builder = PromptBuilder()
    p.loader = DocumentLoader()
    p.chunker = RecursiveChunker(chunk_size=512, overlap=50)
    p.prompt_template = 'standard'
    return p


# ── Test loading ───────────────────────────────────────────────────────────────
def test_loads_with_metadata(tmp_path):
    f = tmp_path / 'policy.txt'
    f.write_text('Refunds within 30 days.')
    docs = DocumentLoader().load_file(str(f))
    assert docs[0].metadata['filename'] == 'policy.txt'
    assert 'Refunds within 30 days.' in docs[0].content


def test_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        DocumentLoader().load_file('/nonexistent/policy.txt')


def test_markdown_file_loads(tmp_path):
    f = tmp_path / 'notes.md'
    f.write_text('# Refund Policy\n\nRefunds within 30 days.')
    docs = DocumentLoader().load_file(f)
    assert docs and 'Refunds' in docs[0].content
    assert docs[0].metadata['file_type'] == '.md'


# ── Test chunking ──────────────────────────────────────────────────────────────
def test_metadata_propagated_to_chunks():
    chunks = RecursiveChunker(50).chunk(Document('x' * 200, {'source': 'doc.pdf'}))
    for c in chunks:
        assert c.metadata['source'] == 'doc.pdf'


def test_chunks_cover_all_content():
    # A chunker that silently drops content is a serious bug
    text = ' '.join(f'word{i}' for i in range(300))
    chunks = RecursiveChunker(chunk_size=200, overlap=20).chunk(Document(text, {}))
    joined = ' '.join(c.content for c in chunks)
    for i in range(300):
        assert f'word{i}' in joined, f'Chunker dropped word{i}'


def test_chunk_sizes_within_bounds():
    text = 'Sentence number one. ' * 100
    chunks = RecursiveChunker(chunk_size=100, overlap=10).chunk(Document(text, {}))
    assert chunks
    for c in chunks:
        assert len(c.content) <= 100 + 20   # small tolerance for boundary snapping


def test_chunk_indices_are_sequential():
    chunks = RecursiveChunker(50).chunk(Document('y' * 300, {'source': 'a.txt'}))
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert all(c.total_chunks == len(chunks) for c in chunks)


# ── Test prompt building ───────────────────────────────────────────────────────
def test_prompt_includes_context_and_sources():
    chunks = [{'content': 'Refunds accepted within 30 days.',
               'metadata': {'source': 'policy.txt'}, 'score': 0.92}]
    prompt = PromptBuilder().build('Refund policy?', chunks)
    assert 'Refunds accepted within 30 days.' in prompt.context_block
    assert prompt.sources == ['policy.txt']
    messages = prompt.to_messages()
    assert messages[0]['role'] == 'system'
    assert 'Refund policy?' in messages[-1]['content']


def test_prompt_with_no_chunks_says_so():
    prompt = PromptBuilder().build('Sky color?', [])
    assert prompt.sources == []
    assert 'No relevant documents' in prompt.context_block


# ── MOST IMPORTANT: grounding test ─────────────────────────────────────────────
def test_answer_references_retrieved_content(pipeline, mock_llm):
    chunks = [{'content': 'Refunds accepted within 30 days.',
               'metadata': {'source': 'policy.txt'}, 'score': 0.92}]
    pipeline.retriever.retrieve.return_value = chunks
    mock_llm.complete.return_value = 'Refunds are accepted within 30 days.'
    result = pipeline.query('Refund policy?', mock_llm)
    # Answer MUST reference retrieved content — not hallucinate
    assert '30 days' in result['answer'], 'Possible hallucination!'
    assert result['sources'] == ['policy.txt']
    assert result['chunks_retrieved'] == 1
    assert result['top_score'] == 0.92


def test_retrieved_context_reaches_the_llm(pipeline, mock_llm):
    # The context injection path itself: the LLM must SEE the retrieved chunk
    pipeline.retriever.retrieve.return_value = [
        {'content': 'Refunds accepted within 30 days.',
         'metadata': {'source': 'policy.txt'}, 'score': 0.9}]
    mock_llm.complete.return_value = 'Refunds within 30 days.'
    pipeline.query('Refund policy?', mock_llm)
    kwargs = mock_llm.complete.call_args.kwargs
    sent = kwargs['prompt'] + ' '.join(m['content'] for m in kwargs['history'])
    assert 'Refunds accepted within 30 days.' in sent


def test_no_knowledge_when_context_empty(pipeline, mock_llm):
    pipeline.retriever.retrieve.return_value = []
    mock_llm.complete.return_value = 'I don\'t have info about that.'
    result = pipeline.query('Sky color?', mock_llm)
    assert 'don\'t have' in result['answer'].lower()
    assert result['chunks_retrieved'] == 0
    assert result['top_score'] == 0.0


# ── Retrieval quality: hit rate ────────────────────────────────────────────────
def test_retrieval_hit_rate():
    """
    Given questions with a known answer document, does the retriever return
    that document in the top-K? Here the retriever is mocked with a lookup
    table; the integration suite runs this against the real embedder.
    """
    corpus = {
        'Refund policy?':   [{'content': '...', 'metadata': {'source': 'policy.txt'}, 'score': 0.9}],
        'Shipping times?':  [{'content': '...', 'metadata': {'source': 'shipping.txt'}, 'score': 0.8}],
        'Reset password?':  [{'content': '...', 'metadata': {'source': 'billing.txt'}, 'score': 0.4}],
    }
    expected = {'Refund policy?': 'policy.txt',
                'Shipping times?': 'shipping.txt',
                'Reset password?': 'account.txt'}
    retriever = MagicMock()
    retriever.retrieve.side_effect = lambda q: corpus[q]
    hits = sum(
        1 for q, src in expected.items()
        if any(c['metadata']['source'] == src for c in retriever.retrieve(q))
    )
    hit_rate = hits / len(expected)
    assert hit_rate == pytest.approx(2 / 3)
