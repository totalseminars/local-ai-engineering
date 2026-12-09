# tests/test_llm_outputs.py
"""
Unit Testing LLM Outputs: Property Assertions (Module 11.03).

Don't assert exact outputs: assert properties. Every valid response must
contain the required content, be valid JSON with the required fields, stay
within length bounds, and contain no forbidden strings. Those properties hold
across the natural variation in model outputs. Exact string matches don't.
"""
import pytest, json, re
from unittest.mock import MagicMock

from tests.conftest import RESPONSE_FIXTURES, make_openai_mock

pytestmark = pytest.mark.unit


class LLMOutputAssertions:
    """
    Property assertions for LLM outputs.

    Static methods take the output explicitly:
        a = LLMOutputAssertions()
        a.assert_contains_all(output, ['Paris', 'capital', 'France'])

    Instance methods form a fluent interface (every method returns self):
        LLMOutputAssertions(output).contains_all(['Paris']).within_length_bounds(10, 100)
    """

    def __init__(self, output: str = ''):
        self.output = output

    # ── Static property assertions ─────────────────────────────────────────
    @staticmethod
    def assert_contains_all(output: str, required: list[str]) -> None:
        missing = [r for r in required if r.lower() not in output.lower()]
        assert not missing, f'Output missing: {missing}'

    @staticmethod
    def assert_valid_json(output: str, required_fields: list[str] | None = None) -> dict:
        clean = re.sub(r'^`+(?:json)?\n?', '', output.strip())
        clean = re.sub(r'`+$', '', clean.strip())   # also strip the closing fence (see json_fences fixture)
        data = json.loads(clean)   # Fails test if not valid JSON
        if required_fields:
            missing = [f for f in required_fields if f not in data]
            assert not missing, f'JSON missing fields: {missing}'
        return data

    @staticmethod
    def assert_word_count_between(output: str, min_w: int, max_w: int) -> None:
        words = len(output.split())
        assert min_w <= words <= max_w, f'Words: {words} not in [{min_w},{max_w}]'

    @staticmethod
    def assert_no_forbidden_strings(output: str, forbidden: list[str]) -> None:
        found = [f for f in forbidden if f.lower() in output.lower()]
        assert not found, f'Output contains forbidden strings: {found}'

    @staticmethod
    def assert_matches_format(output: str, pattern: str) -> None:
        assert re.search(pattern, output, re.DOTALL), \
            f'Output does not match format {pattern!r}: {output[:80]!r}'

    @staticmethod
    def assert_semantic_similarity(output: str, reference: str, embed_fn,
                                   min_similarity: float = 0.8) -> float:
        """Embedding cosine similarity rather than string matching."""
        a, b = embed_fn(output), embed_fn(reference)
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = sum(x * x for x in a) ** 0.5
        norm_b = sum(y * y for y in b) ** 0.5
        similarity = dot / (norm_a * norm_b) if norm_a and norm_b else 0.0
        assert similarity >= min_similarity, \
            f'Semantic similarity {similarity:.3f} below {min_similarity}'
        return similarity

    @staticmethod
    def majority_passes(check, n: int = 5) -> bool:
        """
        Handle non-determinism: run `check` N times, pass if more than half succeed.
        `check` is a zero-arg callable that raises AssertionError on failure.
        """
        passes = 0
        for _ in range(n):
            try:
                check()
                passes += 1
            except AssertionError:
                pass
        assert passes > n / 2, f'Only {passes}/{n} runs passed'
        return True

    # ── Fluent interface ───────────────────────────────────────────────────
    def contains_all(self, required: list[str]) -> 'LLMOutputAssertions':
        self.assert_contains_all(self.output, required)
        return self

    def matches_format(self, pattern: str) -> 'LLMOutputAssertions':
        self.assert_matches_format(self.output, pattern)
        return self

    def no_forbidden_strings(self, forbidden: list[str]) -> 'LLMOutputAssertions':
        self.assert_no_forbidden_strings(self.output, forbidden)
        return self

    def within_length_bounds(self, min_w: int, max_w: int) -> 'LLMOutputAssertions':
        self.assert_word_count_between(self.output, min_w, max_w)
        return self

    def valid_json(self, required_fields: list[str] | None = None) -> 'LLMOutputAssertions':
        self.assert_valid_json(self.output, required_fields)
        return self

    def semantic_similarity(self, reference: str, embed_fn,
                            min_similarity: float = 0.8) -> 'LLMOutputAssertions':
        self.assert_semantic_similarity(self.output, reference, embed_fn, min_similarity)
        return self


# ── Tests ──────────────────────────────────────────────────────────────────────
a = LLMOutputAssertions()


def test_contains_all_required_facts():
    output = 'Paris is the capital of France.'
    a.assert_contains_all(output, ['Paris', 'capital', 'France'])


def test_contains_all_reports_missing():
    with pytest.raises(AssertionError, match='Output missing'):
        a.assert_contains_all('Paris is a city.', ['Paris', 'France'])


def test_valid_json_with_required_fields():
    data = a.assert_valid_json(RESPONSE_FIXTURES['json_full'], ['name', 'category', 'priority'])
    assert data['name'] == 'Carol'


def test_valid_json_strips_code_fences():
    data = a.assert_valid_json(RESPONSE_FIXTURES['json_fences'], ['name'])
    assert data == {'name': 'Bob'}


def test_valid_json_reports_missing_fields():
    with pytest.raises(AssertionError, match='JSON missing fields'):
        a.assert_valid_json(RESPONSE_FIXTURES['json_clean'], ['name', 'priority'])


def test_invalid_json_fails():
    with pytest.raises(json.JSONDecodeError):
        a.assert_valid_json('not json at all')


def test_word_count_between():
    a.assert_word_count_between('one two three four five', 3, 10)
    with pytest.raises(AssertionError, match='Words:'):
        a.assert_word_count_between('one two', 3, 10)


def test_no_forbidden_strings():
    a.assert_no_forbidden_strings('Refunds within 30 days.', ['As an AI', 'I cannot'])
    with pytest.raises(AssertionError):
        a.assert_no_forbidden_strings('As an AI language model...', ['as an ai'])


@pytest.mark.parametrize('key', ['billing', 'billing_verbose', 'billing_upper'])
def test_classification_property_holds_across_variants(key):
    # Same classification, three different surface forms: property passes all
    output = RESPONSE_FIXTURES[key]
    assert 'billing' in output.lower()


def test_classification_exact_label():
    output = RESPONSE_FIXTURES['billing']
    assert output in ('billing', 'technical', 'account')  # classification


def test_fluent_chain():
    output = 'Paris is the capital of France. It is known for the Eiffel Tower.'
    (LLMOutputAssertions(output)
        .contains_all(['Paris', 'France'])
        .matches_format(r'^[A-Z].*\.$')
        .no_forbidden_strings(['as an AI'])
        .within_length_bounds(5, 50))


def test_semantic_similarity_with_fake_embedder():
    # Deterministic bag-of-words embedder stands in for a real embedding model
    vocab = ['refund', 'days', 'policy', 'weather', 'sky']

    def embed(text: str) -> list[float]:
        words = text.lower().split()
        return [float(sum(1 for w in words if w.startswith(v))) for v in vocab]

    a.assert_semantic_similarity('refund policy: 30 days', 'refund within days per policy',
                                 embed, min_similarity=0.8)
    with pytest.raises(AssertionError, match='Semantic similarity'):
        a.assert_semantic_similarity('refund policy', 'sky weather', embed)


def test_majority_passes_tolerates_minority_failures():
    calls = iter([True, False, True, True, False])

    def flaky_check():
        assert next(calls)

    assert a.majority_passes(flaky_check, n=5)


def test_majority_passes_fails_when_mostly_failing():
    calls = iter([False, False, True, False, False])

    def failing_check():
        assert next(calls)

    with pytest.raises(AssertionError, match='runs passed'):
        a.majority_passes(failing_check, n=5)


def test_property_assertions_on_mocked_client_output():
    client = make_openai_mock(RESPONSE_FIXTURES['rag_grounded'])
    output = client.chat.completions.create(
        model='llama3.1:8b', messages=[{'role': 'user', 'content': 'Refund policy?'}]
    ).choices[0].message.content
    a.assert_contains_all(output, ['30 days', 'policy.pdf'])
    a.assert_word_count_between(output, 3, 50)
