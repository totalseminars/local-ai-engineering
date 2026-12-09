# tests/test_evaluation.py
"""
Evaluation Frameworks: LLM-as-Judge (Module 11.07).

Unit tests for the evaluation framework run with a MOCKED judge so they are
fast and deterministic. The real nightly eval (pytest -m eval) points
LLMJudgeEvaluator at a live Ollama judge model.
"""
import json
import pytest
from unittest.mock import MagicMock

from tests.conftest import make_openai_mock, make_sequence_mock
from tests.evaluation import (
    EvalCase, EvalResult, EvalMetrics, JUDGE_SYSTEM,
    ExactMatchEvaluator, PropertyEvaluator, LLMJudgeEvaluator, EvalRunner,
)

pytestmark = pytest.mark.unit


def _judge_json(accuracy=5, completeness=4, clarity=4, instruction_following=5,
                overall=None, reasoning='Correct and clear.') -> str:
    overall = overall if overall is not None else (accuracy + completeness + clarity + instruction_following) / 4
    return json.dumps({'accuracy': accuracy, 'completeness': completeness, 'clarity': clarity,
                       'instruction_following': instruction_following,
                       'overall': overall, 'reasoning': reasoning})


EVAL_CASES = [
    EvalCase(id='capital', question='What is the capital of France?', expected='Paris',
             required=['Paris']),
    EvalCase(id='billing', question='My invoice is wrong', expected='billing',
             required=['billing'], max_words=5),
    EvalCase(id='refund', question='What is the refund policy?', expected='30 days',
             required=['30 days'], forbidden=['As an AI']),
]


def _sut(question: str) -> str:
    table = {
        'What is the capital of France?': 'The capital of France is Paris.',
        'My invoice is wrong': 'billing',
        'What is the refund policy?': 'As an AI I believe refunds are within 30 days.',
    }
    return table[question]


# ── Evaluators ─────────────────────────────────────────────────────────────────
def test_exact_match_evaluator():
    ev = ExactMatchEvaluator()
    assert ev.evaluate('q', 'Billing', 'billing').passed
    assert not ev.evaluate('q', 'billing inquiry', 'billing').passed
    assert ev.evaluate('q', 'billing', None).error


def test_property_evaluator_scores_fraction_of_checks():
    ev = PropertyEvaluator(threshold=1.0)
    case = EVAL_CASES[2]
    result = ev.evaluate(case.question, 'As an AI I believe refunds are within 30 days.',
                         case.expected, case=case)
    assert result.dimensions['required:30 days'] is True
    assert result.dimensions['forbidden:As an AI'] is False
    assert 0 < result.score < 1
    assert not result.passed


def test_llm_judge_uses_judge_prompt_and_json_mode():
    judge = make_openai_mock(_judge_json())
    ev = LLMJudgeEvaluator(judge, model='llama3.1:8b')
    result = ev.evaluate('What is the capital of France?', 'Paris.', expected='Paris')
    kwargs = judge.chat.completions.create.call_args.kwargs
    assert kwargs['messages'][0] == {'role': 'system', 'content': JUDGE_SYSTEM}
    assert 'Q: What is the capital of France?' in kwargs['messages'][1]['content']
    assert 'A: Paris.' in kwargs['messages'][1]['content']
    assert kwargs['temperature'] == 0.0
    assert kwargs['response_format'] == {'type': 'json_object'}
    assert result.score == pytest.approx(4.5 / 5.0)
    assert result.dimensions['accuracy'] == 5
    assert result.passed


def test_llm_judge_does_not_reveal_source_model():
    judge = make_openai_mock(_judge_json())
    LLMJudgeEvaluator(judge).evaluate('q', 'a')
    sent = json.dumps(judge.chat.completions.create.call_args.kwargs['messages'])
    assert 'llama3.1:8b' not in sent.replace(JUDGE_SYSTEM, '')


def test_llm_judge_handles_invalid_json():
    judge = make_openai_mock('Sure! Here is my evaluation: great answer.')
    result = LLMJudgeEvaluator(judge).evaluate('q', 'a')
    assert result.score == 0.0 and not result.passed and result.error


def test_llm_judge_below_threshold_fails():
    judge = make_openai_mock(_judge_json(accuracy=2, completeness=2, clarity=3,
                                         instruction_following=2, overall=2.25))
    result = LLMJudgeEvaluator(judge, threshold=0.7).evaluate('q', 'a')
    assert result.score == pytest.approx(0.45)
    assert not result.passed


# ── Runner ─────────────────────────────────────────────────────────────────────
def test_eval_runner_with_property_evaluator():
    runner = EvalRunner(sut=_sut, evaluator=PropertyEvaluator(), threshold=1.0)
    report, results = runner.run(EVAL_CASES)
    assert report['total'] == 3
    assert report['passed'] == 2
    assert report['pass_rate'] == pytest.approx(2 / 3)
    assert report['failed_cases'] == ['refund']
    assert [r.case_id for r in results] == ['capital', 'billing', 'refund']


def test_eval_runner_with_mocked_judge():
    judge = make_sequence_mock([
        _judge_json(5, 5, 5, 5),
        _judge_json(4, 4, 4, 4),
        _judge_json(2, 2, 3, 2),
    ])
    runner = EvalRunner(sut=_sut, evaluator=LLMJudgeEvaluator(judge), threshold=0.7)
    report, results = runner.run(EVAL_CASES)
    assert report['pass_rate'] == pytest.approx(2 / 3)
    assert report['mean_score'] == pytest.approx((1.0 + 0.8 + 0.45) / 3)
    assert report['dimension_means']['accuracy'] == pytest.approx((5 + 4 + 2) / 3)
    assert report['failed_cases'] == ['refund']
    assert sum(report['score_distribution'].values()) == 3


def test_eval_runner_survives_sut_exception():
    def broken(q):
        raise RuntimeError('model server down')
    runner = EvalRunner(sut=broken, evaluator=PropertyEvaluator())
    report, results = runner.run(EVAL_CASES[:1])
    assert report['pass_rate'] == 0.0
    assert 'model server down' in results[0].error


def test_eval_metrics_serializes():
    metrics = EvalMetrics(total=1, passed=1, pass_rate=1.0, mean_score=0.9)
    assert json.dumps(metrics.to_dict())


# ── Nightly: real judge model ──────────────────────────────────────────────────
@pytest.mark.eval
def test_live_judge_scores_a_correct_answer(ollama_running):
    from openai import OpenAI
    judge_client = OpenAI(base_url='http://localhost:11434/v1', api_key='ollama')
    ev = LLMJudgeEvaluator(judge_client, model='llama3.1:8b')
    result = ev.evaluate('What is the capital of France?', 'The capital of France is Paris.',
                         expected='Paris')
    assert result.score >= 0.7, result.reasoning
