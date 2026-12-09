# tests/test_regression.py
"""
Regression Testing + Dataset Management (Module 11.08).

Store baselines after every good run. Alert when pass rate drops >5%.
Build the TestDataset continuously from manual curation, production
failures, and adversarial cases.
"""
import json
import pytest

from tests.evaluation import (
    EvalCase, PropertyEvaluator, EvalRunner,
    RegressionBaseline, RegressionTestSuite, TestDataset,
)

pytestmark = pytest.mark.unit

GOOD_REPORT = {'total': 20, 'passed': 18, 'pass_rate': 0.90, 'mean_score': 0.85,
               'dimension_means': {'accuracy': 4.2, 'clarity': 4.0}, 'failed_cases': ['c1', 'c2']}


# ── Regression suite ───────────────────────────────────────────────────────────
def test_first_run_creates_baseline(tmp_path):
    suite = RegressionTestSuite(baseline_dir=tmp_path, regression_threshold=0.05)
    comparison = suite.run_and_compare(
        suite_name='ticket_classifier',
        current_report=GOOD_REPORT,
        prompt_version='support_v3',
        model='llama3.1:8b')
    assert comparison['first_run'] and not comparison['regression']
    assert comparison['baseline_updated']
    stored = suite.load_baseline('ticket_classifier')
    assert isinstance(stored, RegressionBaseline)
    assert stored.pass_rate == 0.90
    assert stored.prompt_version == 'support_v3' and stored.model == 'llama3.1:8b'
    assert (tmp_path / 'ticket_classifier.json').exists()


def test_small_drop_within_threshold_is_not_regression(tmp_path):
    suite = RegressionTestSuite(baseline_dir=tmp_path, regression_threshold=0.05)
    suite.run_and_compare('s', GOOD_REPORT, 'v1', 'llama3.1:8b')
    slightly_worse = {**GOOD_REPORT, 'pass_rate': 0.87}   # 3% drop: normal variance
    comparison = suite.run_and_compare('s', slightly_worse, 'v2', 'llama3.1:8b')
    assert not comparison['regression']
    assert comparison['drop'] == pytest.approx(0.03)
    assert comparison['baseline_updated']


def test_drop_over_threshold_is_regression_and_keeps_old_baseline(tmp_path):
    suite = RegressionTestSuite(baseline_dir=tmp_path, regression_threshold=0.05)
    suite.run_and_compare('s', GOOD_REPORT, 'v1', 'llama3.1:8b')
    regressed = {**GOOD_REPORT, 'pass_rate': 0.80, 'failed_cases': ['c1', 'c2', 'c7', 'c9']}
    comparison = suite.run_and_compare('s', regressed, 'v2', 'llama3.1:8b')
    assert comparison['regression']
    assert comparison['drop'] == pytest.approx(0.10)
    assert comparison['newly_failed'] == ['c7', 'c9']
    assert not comparison['baseline_updated']
    # A regressed run must NOT overwrite the good baseline
    assert suite.load_baseline('s').prompt_version == 'v1'
    print(f'REGRESSION: dropped {comparison["drop"]:.1%}')


def test_dimension_drops_reported(tmp_path):
    suite = RegressionTestSuite(baseline_dir=tmp_path)
    suite.run_and_compare('s', GOOD_REPORT, 'v1', 'm')
    worse_accuracy = {**GOOD_REPORT, 'dimension_means': {'accuracy': 3.6, 'clarity': 4.0}}
    comparison = suite.run_and_compare('s', worse_accuracy, 'v2', 'm')
    assert 'accuracy' in comparison['dimension_drops']
    assert 'clarity' not in comparison['dimension_drops']


def test_history_is_appended(tmp_path):
    suite = RegressionTestSuite(baseline_dir=tmp_path)
    suite.run_and_compare('s', GOOD_REPORT, 'v1', 'm')
    suite.run_and_compare('s', GOOD_REPORT, 'v2', 'm')
    lines = (tmp_path / 's.history.jsonl').read_text().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[1])['prompt_version'] == 'v2'


def test_baseline_from_real_eval_report(tmp_path):
    cases = [EvalCase(id='a', question='q1', required=['yes']),
             EvalCase(id='b', question='q2', required=['yes'])]
    runner = EvalRunner(sut=lambda q: 'yes', evaluator=PropertyEvaluator())
    report, _ = runner.run(cases)
    comparison = RegressionTestSuite(baseline_dir=tmp_path).run_and_compare(
        'live', report, 'v1', 'llama3.1:8b')
    assert comparison['current_pass_rate'] == 1.0


# ── Test dataset ───────────────────────────────────────────────────────────────
def test_dataset_loads_committed_cases():
    dataset = TestDataset('tests/data/cases.json')
    assert len(dataset) >= 8
    edge_cases = dataset.filter(['edge_case'])    # Highest value, run first
    adversarial = dataset.filter(['adversarial'])
    assert edge_cases and adversarial
    assert all(c['source'] == 'production' for c in edge_cases)
    print(f'Total: {len(dataset)} | Edge: {len(edge_cases)}')


def test_dataset_add_from_multiple_sources(tmp_path):
    dataset = TestDataset(tmp_path / 'cases.json')
    dataset.add('My invoice is wrong', 'billing',
                tags=['billing', 'typical'], source='manual')
    dataset.add('Charged $0 but no service', 'billing',
                tags=['edge_case'], notes='Prod #1234', source='production')
    dataset.add('This is NOT a billing question', 'technical',
                tags=['adversarial'])
    assert len(dataset) == 3
    assert len(dataset.filter(['edge_case'])) == 1
    assert dataset.filter(source='production')[0]['notes'] == 'Prod #1234'
    # Persisted and reloadable: versioned in git
    reloaded = TestDataset(tmp_path / 'cases.json')
    assert len(reloaded) == 3
    assert reloaded.cases[0]['input'] == 'My invoice is wrong'


def test_dataset_deduplicates_on_input_and_merges_tags(tmp_path):
    dataset = TestDataset(tmp_path / 'cases.json')
    dataset.add('Same input', 'billing', tags=['a'])
    dataset.add('Same input', 'billing', tags=['b'])
    assert len(dataset) == 1
    assert dataset.cases[0]['tags'] == ['a', 'b']


def test_dataset_supports_jsonl(tmp_path):
    dataset = TestDataset(tmp_path / 'cases.jsonl')
    dataset.add('x', 'billing')
    dataset.add('y', 'technical')
    lines = (tmp_path / 'cases.jsonl').read_text().splitlines()
    assert len(lines) == 2 and json.loads(lines[0])['input'] == 'x'
    assert len(TestDataset(tmp_path / 'cases.jsonl')) == 2


def test_dataset_cases_drive_property_eval():
    dataset = TestDataset('tests/data/cases.json')
    cases = [EvalCase(id=c['id'], question=c['input'], expected=c['expected'], tags=c['tags'])
             for c in dataset.filter(['typical'])]
    # Perfect classifier stand-in: returns the expected label
    lookup = {c.question: c.expected for c in cases}
    report, _ = EvalRunner(sut=lambda q: lookup[q], evaluator=PropertyEvaluator()).run(cases)
    assert report['pass_rate'] == 1.0
