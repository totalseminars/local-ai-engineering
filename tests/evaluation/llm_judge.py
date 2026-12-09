# tests/evaluation/llm_judge.py
"""
Evaluation Frameworks: LLM-as-Judge (Module 11.07).

Three evaluators share one interface (evaluate(question, output, expected) -> EvalResult):
  - ExactMatchEvaluator: classification / short answers with one right label
  - PropertyEvaluator:   required strings, forbidden strings, length bounds
  - LLMJudgeEvaluator:   a judge model scores accuracy, completeness, clarity,
                         instruction_following on a 1-5 scale

EvalRunner runs the system-under-test on every EvalCase, scores each output,
and produces a structured report (pass rate, mean score, per-dimension
averages, score distribution, failed cases) that goes straight into MLflow
or a dashboard.
"""
import json, time, statistics
from dataclasses import dataclass, field, asdict
from typing import Callable, Optional
from openai import OpenAI


# ── Data structures ────────────────────────────────────────────────────────────
@dataclass
class EvalCase:
    """One evaluation input with its expected properties."""
    id: str
    question: str
    expected: Optional[str] = None            # Reference answer (optional)
    required: list[str] = field(default_factory=list)
    forbidden: list[str] = field(default_factory=list)
    min_words: int = 0
    max_words: int = 10_000
    tags: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


@dataclass
class EvalResult:
    """Score for one case. score is normalized to [0, 1]."""
    case_id: str
    score: float
    passed: bool
    output: str = ""
    dimensions: dict = field(default_factory=dict)   # e.g. {'accuracy': 4, ...}
    reasoning: str = ""
    duration_ms: float = 0.0
    error: str = ""


@dataclass
class EvalMetrics:
    """Aggregated results: log to MLflow, compare across versions, dashboard."""
    total: int
    passed: int
    pass_rate: float
    mean_score: float
    dimension_means: dict = field(default_factory=dict)
    score_distribution: dict = field(default_factory=dict)
    failed_cases: list[str] = field(default_factory=list)
    threshold: float = 0.7
    duration_s: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


# ── Judge prompt ───────────────────────────────────────────────────────────────
# The judge gets the question, the response, and optionally a reference answer.
# It does NOT get told which model produced the response.
JUDGE_SYSTEM = '''Score this response 1-5 on:
accuracy, completeness, clarity, instruction_following.
Return JSON: {accuracy, completeness, clarity,
instruction_following, overall, reasoning}'''

JUDGE_DIMENSIONS = ['accuracy', 'completeness', 'clarity', 'instruction_following']


# ── Evaluators ─────────────────────────────────────────────────────────────────
class ExactMatchEvaluator:
    """Case-insensitive exact match against the expected answer."""

    def __init__(self, threshold: float = 1.0):
        self.threshold = threshold

    def evaluate(self, question: str, output: str, expected: str | None = None,
                 case: EvalCase | None = None) -> EvalResult:
        case_id = case.id if case else ''
        if expected is None:
            return EvalResult(case_id=case_id, score=0.0, passed=False, output=output,
                              error='No expected answer for exact match')
        hit = output.strip().lower() == expected.strip().lower()
        return EvalResult(case_id=case_id, score=1.0 if hit else 0.0, passed=hit,
                          output=output, reasoning=f'expected={expected!r}')


class PropertyEvaluator:
    """
    Property-based scoring: fraction of properties satisfied.
    Properties come from the EvalCase: required, forbidden, min/max words.
    """

    def __init__(self, threshold: float = 1.0):
        self.threshold = threshold

    def evaluate(self, question: str, output: str, expected: str | None = None,
                 case: EvalCase | None = None) -> EvalResult:
        case = case or EvalCase(id='', question=question, expected=expected)
        checks: dict[str, bool] = {}
        lower = output.lower()
        for r in case.required:
            checks[f'required:{r}'] = r.lower() in lower
        for f in case.forbidden:
            checks[f'forbidden:{f}'] = f.lower() not in lower
        words = len(output.split())
        checks['length'] = case.min_words <= words <= case.max_words
        if expected is not None and not case.required:
            checks['expected'] = expected.lower() in lower
        score = sum(checks.values()) / len(checks) if checks else 1.0
        failed = [k for k, ok in checks.items() if not ok]
        return EvalResult(case_id=case.id, score=score, passed=score >= self.threshold,
                          output=output, dimensions=checks,
                          reasoning=f'failed checks: {failed}' if failed else 'all checks passed')


class LLMJudgeEvaluator:
    """
    LLM-as-judge: a separate model scores the output on four dimensions (1-5).
    overall / 5 becomes the normalized score.
    """

    def __init__(self, judge_client: OpenAI, model: str = 'llama3.1:8b',
                 threshold: float = 0.7):
        self.judge_client = judge_client
        self.model = model
        self.threshold = threshold

    def evaluate(self, question: str, output: str, expected: str | None = None,
                 case: EvalCase | None = None) -> EvalResult:
        case_id = case.id if case else ''
        user = f'Q: {question}\nA: {output}'
        if expected:
            user += f'\nReference answer: {expected}'
        start = time.perf_counter()
        raw = self.judge_client.chat.completions.create(
            model=self.model,
            messages=[{'role': 'system', 'content': JUDGE_SYSTEM},
                      {'role': 'user', 'content': user}],
            temperature=0.0,
            response_format={'type': 'json_object'},
        ).choices[0].message.content
        duration_ms = (time.perf_counter() - start) * 1000
        try:
            scores = json.loads(raw)
        except json.JSONDecodeError as e:
            return EvalResult(case_id=case_id, score=0.0, passed=False, output=output,
                              duration_ms=duration_ms, error=f'Judge returned invalid JSON: {e}')
        dims = {d: float(scores.get(d, 0)) for d in JUDGE_DIMENSIONS}
        overall = float(scores.get('overall') or (statistics.mean(dims.values()) if dims else 0))
        score = overall / 5.0
        return EvalResult(
            case_id=case_id,
            score=score,
            passed=score >= self.threshold,
            output=output,
            dimensions=dims,
            reasoning=str(scores.get('reasoning', '')),
            duration_ms=duration_ms,
        )


# ── Runner ─────────────────────────────────────────────────────────────────────
class EvalRunner:
    """
    Run the system-under-test on every case, score with the evaluator,
    aggregate into a report.

        runner = EvalRunner(sut=my_chat_fn, evaluator=LLMJudgeEvaluator(judge_client), threshold=0.7)
        report, results = runner.run(eval_cases)
        print(f'Pass rate: {report["pass_rate"]:.0%}')
    """

    def __init__(self, sut: Callable[[str], str], evaluator, threshold: float = 0.7):
        self.sut = sut
        self.evaluator = evaluator
        self.threshold = threshold

    def run(self, cases: list[EvalCase]) -> tuple[dict, list[EvalResult]]:
        start = time.perf_counter()
        results: list[EvalResult] = []
        for case in cases:
            case_start = time.perf_counter()
            try:
                output = self.sut(case.question)
            except Exception as e:
                results.append(EvalResult(case_id=case.id, score=0.0, passed=False,
                                          error=f'SUT raised {type(e).__name__}: {e}',
                                          duration_ms=(time.perf_counter() - case_start) * 1000))
                continue
            result = self.evaluator.evaluate(case.question, output, case.expected, case=case)
            result.case_id = case.id
            result.passed = result.score >= self.threshold and not result.error
            if not result.duration_ms:
                result.duration_ms = (time.perf_counter() - case_start) * 1000
            results.append(result)
        report = self.aggregate(results, time.perf_counter() - start)
        return report.to_dict(), results

    def aggregate(self, results: list[EvalResult], duration_s: float = 0.0) -> EvalMetrics:
        total = len(results)
        passed = sum(1 for r in results if r.passed)
        scores = [r.score for r in results]
        # Per-dimension averages (only for numeric dimensions, e.g. judge scores)
        dim_values: dict[str, list[float]] = {}
        for r in results:
            for k, v in r.dimensions.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    dim_values.setdefault(k, []).append(float(v))
        dimension_means = {k: statistics.mean(v) for k, v in dim_values.items()}
        # Score distribution in 0.2-wide buckets
        distribution: dict[str, int] = {}
        for s in scores:
            bucket = min(int(s * 5), 4)
            key = f'{bucket / 5:.1f}-{(bucket + 1) / 5:.1f}'
            distribution[key] = distribution.get(key, 0) + 1
        return EvalMetrics(
            total=total,
            passed=passed,
            pass_rate=passed / total if total else 0.0,
            mean_score=statistics.mean(scores) if scores else 0.0,
            dimension_means=dimension_means,
            score_distribution=dict(sorted(distribution.items())),
            failed_cases=[r.case_id for r in results if not r.passed],
            threshold=self.threshold,
            duration_s=duration_s,
        )
