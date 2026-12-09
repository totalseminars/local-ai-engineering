# tests/evaluation/__init__.py
"""Evaluation frameworks (Module 11.07) and regression testing (Module 11.08)."""
from tests.evaluation.llm_judge import (
    EvalCase,
    EvalResult,
    EvalMetrics,
    JUDGE_SYSTEM,
    ExactMatchEvaluator,
    PropertyEvaluator,
    LLMJudgeEvaluator,
    EvalRunner,
)
from tests.evaluation.regression import (
    RegressionBaseline,
    RegressionTestSuite,
    TestDataset,
)

__all__ = [
    "EvalCase", "EvalResult", "EvalMetrics", "JUDGE_SYSTEM",
    "ExactMatchEvaluator", "PropertyEvaluator", "LLMJudgeEvaluator", "EvalRunner",
    "RegressionBaseline", "RegressionTestSuite", "TestDataset",
]
