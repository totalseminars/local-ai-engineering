# tests/integration/test_rag_live.py
"""
Live RAG integration (Module 11.05, retrieval quality).

Hit rate: given a question and a corpus where we KNOW which document holds
the answer, does the retriever return that document in the top-K? Low hit
rate means the embedding model, chunking, or similarity threshold needs work.

Needs Ollama with nomic-embed-text pulled. Runs on every PR (pytest -m integration).
"""
import pytest

pytestmark = pytest.mark.integration

CORPUS = {
    'policy.txt':   'Refunds are accepted within 30 days of purchase with a receipt.',
    'shipping.txt': 'Standard shipping takes 3 to 5 business days. Express is overnight.',
    'account.txt':  'To reset your password, click Forgot Password on the login page.',
    'hours.txt':    'Our support team is available Monday to Friday, 9am to 6pm.',
}
QUESTIONS = {
    'What is the refund policy?':        'policy.txt',
    'How long does shipping take?':      'shipping.txt',
    'How do I reset my password?':       'account.txt',
    'When is customer support open?':    'hours.txt',
}


@pytest.fixture
def indexed_pipeline(ollama_running, tmp_path):
    from rag.pipeline import RAGPipeline
    from rag.embedders import OllamaEmbedder
    corpus_dir = tmp_path / 'corpus'
    corpus_dir.mkdir()
    for name, text in CORPUS.items():
        (corpus_dir / name).write_text(text)
    pipeline = RAGPipeline(
        embedder=OllamaEmbedder('nomic-embed-text'),
        collection_name='test_hit_rate',
        persist_dir=str(tmp_path / 'chroma'),
        top_k=2,
    )
    assert pipeline.index(str(corpus_dir)) >= len(CORPUS)
    return pipeline


def test_retrieval_hit_rate(indexed_pipeline):
    hits = 0
    for question, expected_source in QUESTIONS.items():
        results = indexed_pipeline.retriever.retrieve(question)
        sources = [r['metadata'].get('filename') or r['metadata'].get('source', '')
                   for r in results]
        if any(expected_source in s for s in sources):
            hits += 1
    hit_rate = hits / len(QUESTIONS)
    assert hit_rate >= 0.75, f'Hit rate {hit_rate:.0%} below 75%'


def test_live_grounding(indexed_pipeline):
    from local_ai_client import LocalAIClient
    client = LocalAIClient()
    result = indexed_pipeline.query('What is the refund policy?', client)
    assert '30 days' in result['answer'], 'Possible hallucination!'
    assert any('policy.txt' in s for s in result['sources'])
