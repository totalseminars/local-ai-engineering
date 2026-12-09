# tests/evaluation/regression.py
"""
Regression Testing + Dataset Management (Module 11.08).

RegressionTestSuite stores a baseline (pass rate, mean score, per-dimension
means) after every good run and compares the next run against it. Any pass
rate drop greater than the threshold (5% by default) is a regression.

TestDataset manages curated test cases in a versioned file. It grows
continuously: manual curation, production failures, adversarial cases.
Add a case from every production failure: the dataset compounds in value.
"""
import json, hashlib, datetime
from pathlib import Path
from dataclasses import dataclass, asdict, field


# ── Baseline storage ───────────────────────────────────────────────────────────
@dataclass
class RegressionBaseline:
    """A snapshot of a suite's results, stored with what produced it."""
    run_id: str
    timestamp: str
    prompt_version: str
    model: str
    suite_name: str
    pass_rate: float
    mean_score: float
    total_cases: int
    dimension_means: dict = field(default_factory=dict)
    failed_cases: list[str] = field(default_factory=list)

    @classmethod
    def from_report(cls, suite_name: str, report: dict,
                    prompt_version: str, model: str) -> 'RegressionBaseline':
        timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
        run_id = hashlib.sha256(
            f'{suite_name}|{prompt_version}|{model}|{timestamp}'.encode()
        ).hexdigest()[:12]
        return cls(
            run_id=run_id,
            timestamp=timestamp,
            prompt_version=prompt_version,
            model=model,
            suite_name=suite_name,
            pass_rate=float(report.get('pass_rate', 0.0)),
            mean_score=float(report.get('mean_score', 0.0)),
            total_cases=int(report.get('total', 0)),
            dimension_means=dict(report.get('dimension_means', {})),
            failed_cases=list(report.get('failed_cases', [])),
        )


class RegressionTestSuite:
    """
    Store baselines, compare every run against the previous good one.

        suite = RegressionTestSuite(regression_threshold=0.05)
        comparison = suite.run_and_compare(
            suite_name='ticket_classifier', current_report=report,
            prompt_version='support_v3', model='llama3.1:8b')
        if comparison['regression']:
            print(f'REGRESSION: dropped {comparison["drop"]:.1%}')
    """

    def __init__(self, baseline_dir: str | Path = 'tests/baselines',
                 regression_threshold: float = 0.05):
        self.baseline_dir = Path(baseline_dir)
        self.regression_threshold = regression_threshold

    # ── storage ──
    def _path(self, suite_name: str) -> Path:
        return self.baseline_dir / f'{suite_name}.json'

    def load_baseline(self, suite_name: str) -> RegressionBaseline | None:
        path = self._path(suite_name)
        if not path.exists():
            return None
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
        return RegressionBaseline(**data)

    def store_baseline(self, baseline: RegressionBaseline) -> Path:
        self.baseline_dir.mkdir(parents=True, exist_ok=True)
        path = self._path(baseline.suite_name)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(asdict(baseline), f, indent=2)
        # Keep history alongside the current baseline
        history = self.baseline_dir / f'{baseline.suite_name}.history.jsonl'
        with open(history, 'a', encoding='utf-8') as f:
            f.write(json.dumps(asdict(baseline)) + '\n')
        return path

    # ── comparison ──
    def compare(self, baseline: RegressionBaseline | None,
                current: RegressionBaseline) -> dict:
        if baseline is None:
            return {
                'regression': False,
                'first_run': True,
                'drop': 0.0,
                'baseline_pass_rate': None,
                'current_pass_rate': current.pass_rate,
                'dimension_drops': {},
                'newly_failed': list(current.failed_cases),
            }
        drop = baseline.pass_rate - current.pass_rate
        dimension_drops = {
            k: baseline.dimension_means[k] - current.dimension_means.get(k, 0.0)
            for k in baseline.dimension_means
            if baseline.dimension_means[k] - current.dimension_means.get(k, 0.0)
               > self.regression_threshold
        }
        return {
            'regression': drop > self.regression_threshold,
            'first_run': False,
            'drop': drop,
            'baseline_pass_rate': baseline.pass_rate,
            'current_pass_rate': current.pass_rate,
            'baseline_run_id': baseline.run_id,
            'baseline_prompt_version': baseline.prompt_version,
            'dimension_drops': dimension_drops,
            'newly_failed': sorted(set(current.failed_cases) - set(baseline.failed_cases)),
        }

    def run_and_compare(self, suite_name: str, current_report: dict,
                        prompt_version: str, model: str,
                        update_baseline: bool = True) -> dict:
        """
        Compare current_report to the stored baseline. On a good run (no
        regression) the current results become the new baseline.
        """
        previous = self.load_baseline(suite_name)
        current = RegressionBaseline.from_report(suite_name, current_report, prompt_version, model)
        comparison = self.compare(previous, current)
        comparison['run_id'] = current.run_id
        if update_baseline and not comparison['regression']:
            self.store_baseline(current)
            comparison['baseline_updated'] = True
        else:
            comparison['baseline_updated'] = False
        return comparison


# ── Test dataset ───────────────────────────────────────────────────────────────
class TestDataset:
    """
    Curated test inputs with expected outputs and metadata, versioned in git.

        dataset = TestDataset('tests/data/cases.json')
        dataset.add('My invoice is wrong', 'billing', tags=['billing', 'typical'], source='manual')
        edge_cases = dataset.filter(['edge_case'])
    """

    __test__ = False   # not a pytest test class

    def __init__(self, path: str | Path = 'tests/data/cases.json'):
        self.path = Path(path)
        self.cases: list[dict] = []
        if self.path.exists():
            self.load()

    def load(self) -> list[dict]:
        text = self.path.read_text(encoding='utf-8')
        if self.path.suffix == '.jsonl':
            self.cases = [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            data = json.loads(text) if text.strip() else []
            self.cases = data['cases'] if isinstance(data, dict) else data
        return self.cases

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.suffix == '.jsonl':
            self.path.write_text(
                ''.join(json.dumps(c) + '\n' for c in self.cases), encoding='utf-8')
        else:
            self.path.write_text(json.dumps(self.cases, indent=2), encoding='utf-8')

    @staticmethod
    def _case_id(input_text: str) -> str:
        return hashlib.sha256(input_text.encode()).hexdigest()[:10]

    def add(self, input_text: str, expected: str, tags: list[str] | None = None,
            notes: str = '', source: str = 'manual', save: bool = True) -> dict:
        """Add a case (deduplicated on input). source: manual | production | adversarial."""
        case_id = self._case_id(input_text)
        for existing in self.cases:
            if existing['id'] == case_id:
                existing['tags'] = sorted(set(existing.get('tags', [])) | set(tags or []))
                if save:
                    self.save()
                return existing
        case = {
            'id': case_id,
            'input': input_text,
            'expected': expected,
            'tags': sorted(set(tags or [])),
            'notes': notes,
            'source': source,
            'added': datetime.date.today().isoformat(),
        }
        self.cases.append(case)
        if save:
            self.save()
        return case

    def filter(self, tags: list[str] | None = None, source: str | None = None) -> list[dict]:
        """Cases matching ANY of the tags (and the source, if given)."""
        result = self.cases
        if tags:
            result = [c for c in result if set(tags) & set(c.get('tags', []))]
        if source:
            result = [c for c in result if c.get('source') == source]
        return result

    def __len__(self) -> int:
        return len(self.cases)

    def __iter__(self):
        return iter(self.cases)
