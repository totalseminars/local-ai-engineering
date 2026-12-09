#!/usr/bin/env python3
# scripts/check_regression.py
"""
Regression gate for CI (Module 11.09).

Runs the evaluation cases in tests/data/cases.json through the system under
test, scores them, compares the pass rate against the stored baseline, and
exits non-zero if the drop exceeds the threshold (5% by default).

    python scripts/check_regression.py --suite ticket_classifier --threshold 0.05
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.evaluation import EvalCase, PropertyEvaluator, EvalRunner, RegressionTestSuite, TestDataset  # noqa: E402


def classify(question: str) -> str:
    """System under test: the ticket classifier from the course prompts."""
    from local_ai_client import LocalAIClient
    client = LocalAIClient()
    return client.complete(
        f"Classify this support ticket as exactly one of: billing, technical, account.\n"
        f"Reply with the single word only.\n\nTicket: {question}",
        temperature=0.0,
    ).strip().lower()


def main() -> int:
    parser = argparse.ArgumentParser(description="Regression gate")
    parser.add_argument("--suite", default="ticket_classifier")
    parser.add_argument("--threshold", type=float, default=0.05)
    parser.add_argument("--prompt-version", default="support_v3")
    parser.add_argument("--model", default="llama3.1:8b")
    parser.add_argument("--dataset", default="tests/data/cases.json")
    parser.add_argument("--baseline-dir", default="tests/baselines")
    args = parser.parse_args()

    dataset = TestDataset(args.dataset)
    cases = [EvalCase(id=c["id"], question=c["input"], expected=c["expected"],
                      required=[c["expected"]], tags=c.get("tags", []))
             for c in dataset]
    runner = EvalRunner(sut=classify, evaluator=PropertyEvaluator(), threshold=1.0)
    report, _ = runner.run(cases)
    print(f"Pass rate: {report['pass_rate']:.0%}  Mean score: {report['mean_score']:.2f}")

    suite = RegressionTestSuite(baseline_dir=args.baseline_dir, regression_threshold=args.threshold)
    comparison = suite.run_and_compare(
        suite_name=args.suite,
        current_report=report,
        prompt_version=args.prompt_version,
        model=args.model,
    )
    if comparison["regression"]:
        print(f"REGRESSION: dropped {comparison['drop']:.1%} "
              f"(baseline {comparison['baseline_pass_rate']:.0%} -> "
              f"current {comparison['current_pass_rate']:.0%})")
        print(f"Newly failed cases: {comparison['newly_failed']}")
        return 1
    print("No regression." + (" (first run: baseline stored)" if comparison["first_run"] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
