# observability/latency.py
"""
Model Latency & Throughput Metrics (Module 12.03).

Time-to-first-token, tokens/sec, and p50/p95/p99 latency via Prometheus
histograms. InferenceTimer is a context manager that wraps every LLM call.
RollingStats is the in-process view (no Prometheus query needed): used by
the /health endpoint to report latency percentiles.

    with InferenceTimer(model='llama3.1:8b') as timer:
        for chunk in client.stream(prompt):
            timer.record_first_token()      # first chunk only (idempotent)
            timer.add_tokens(1)

P99 latency query (Grafana/Prometheus):
    histogram_quantile(0.99, rate(ai_request_duration_seconds_bucket[5m]))
"""
import time, threading, statistics
from dataclasses import dataclass, field
from collections import deque
from prometheus_client import Histogram, Counter, Gauge

# ── Prometheus metrics ─────────────────────────────────────────────────────────
# Buckets cover 100ms (fast small-model answers) to 60s (large models on
# constrained hardware).
AI_REQUEST_DURATION = Histogram(
    'ai_request_duration_seconds',
    'End-to-end LLM request duration (seconds)',
    ['model', 'template_version'],
    buckets=[0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0],
)
AI_LATENCY = AI_REQUEST_DURATION   # alias used on the slides

AI_TTFT = Histogram(
    'ai_time_to_first_token_seconds',
    'Time to first token (seconds)',
    ['model'],
    buckets=[0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0],
)
AI_TPS = Histogram(
    'ai_tokens_per_second',
    'Generation throughput (tokens per second)',
    ['model'],
    buckets=[1, 5, 10, 20, 40, 80, 160],
)
AI_RESPONSE_TOKENS = Histogram(
    'ai_response_tokens',
    'Response length (tokens)',
    ['model'],
    buckets=[16, 64, 128, 256, 512, 1024, 2048, 4096],
)
AI_ACTIVE_REQUESTS = Gauge(
    'ai_active_requests',
    'LLM requests currently in flight',
    ['model'],
)
AI_ERRORS = Counter(
    'ai_error_total',
    'LLM request errors',
    ['model', 'error_type'],
)
AI_TOKENS_TOTAL = Counter(
    'ai_tokens_total',
    'Tokens processed',
    ['model', 'direction'],       # direction: prompt | response
)
MODEL_LOAD_TIME = Gauge(
    'ai_model_load_seconds',
    'Time the model took to load at startup (set once)',
    ['model'],
)


# ── In-process rolling percentiles ─────────────────────────────────────────────
def _percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile: pct in [0, 100]."""
    if not values:
        return 0.0
    ordered = sorted(values)
    k = max(0, min(len(ordered) - 1, int(round(pct / 100.0 * len(ordered) + 0.5)) - 1))
    return ordered[k]


@dataclass
class LatencySummary:
    count: int
    p50: float
    p95: float
    p99: float
    mean: float
    max: float

    def to_dict(self) -> dict:
        return {'count': self.count, 'p50': round(self.p50, 4), 'p95': round(self.p95, 4),
                'p99': round(self.p99, 4), 'mean': round(self.mean, 4), 'max': round(self.max, 4)}


@dataclass
class RollingStats:
    """A deque of recent measurements with p50/p95/p99 on demand. Thread-safe."""
    window: int = 1000
    _values: deque = field(default_factory=deque, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self):
        self._values = deque(self._values, maxlen=self.window)

    def add(self, value: float) -> None:
        with self._lock:
            self._values.append(value)

    def snapshot(self) -> list[float]:
        with self._lock:
            return list(self._values)

    @property
    def p50(self) -> float:
        return _percentile(self.snapshot(), 50)

    @property
    def p95(self) -> float:
        return _percentile(self.snapshot(), 95)

    @property
    def p99(self) -> float:
        return _percentile(self.snapshot(), 99)

    def summary(self) -> LatencySummary:
        values = self.snapshot()
        return LatencySummary(
            count=len(values),
            p50=_percentile(values, 50),
            p95=_percentile(values, 95),
            p99=_percentile(values, 99),
            mean=statistics.mean(values) if values else 0.0,
            max=max(values) if values else 0.0,
        )

    def __len__(self) -> int:
        return len(self.snapshot())


# Shared in-process views (health checks read these)
REQUEST_LATENCY = RollingStats(window=1000)
TTFT_LATENCY    = RollingStats(window=1000)


# ── Context manager ────────────────────────────────────────────────────────────
class InferenceTimer:
    """
    Wraps one LLM call. On entry: start clock, bump active-request gauge.
    On exit: observe duration, tokens/sec, response length; decrement gauge;
    count the error type if the block raised.
    """

    def __init__(self, model: str, template_version: str = 'default',
                 prompt_tokens: int = 0):
        self.model = model
        self.template_version = template_version
        self.prompt_tokens = prompt_tokens
        self._start = 0.0
        self._token_count = 0
        self.first_token_time: float | None = None
        self.duration: float = 0.0
        self.tokens_per_second: float = 0.0

    def __enter__(self):
        self._start = time.perf_counter()
        AI_ACTIVE_REQUESTS.labels(model=self.model).inc()
        return self

    def record_first_token(self):
        """Call when the first streamed chunk arrives (safe to call repeatedly)."""
        if self.first_token_time is None:
            ttft = time.perf_counter() - self._start
            self.first_token_time = ttft
            AI_TTFT.labels(model=self.model).observe(ttft)
            TTFT_LATENCY.add(ttft)

    def add_tokens(self, n: int = 1):
        self._token_count += n

    @property
    def token_count(self) -> int:
        return self._token_count

    def set_token_count(self, n: int):
        """For blocking calls: set the count from the usage block at the end."""
        self._token_count = n

    def __exit__(self, exc_type, exc, tb):
        self.duration = time.perf_counter() - self._start
        AI_ACTIVE_REQUESTS.labels(model=self.model).dec()
        AI_REQUEST_DURATION.labels(
            model=self.model, template_version=self.template_version
        ).observe(self.duration)
        REQUEST_LATENCY.add(self.duration)
        if exc_type is not None:
            AI_ERRORS.labels(model=self.model, error_type=exc_type.__name__).inc()
            return False                       # never swallow the exception
        if self.first_token_time is None:
            # Blocking call: the whole response arrives at once
            self.record_first_token()
        if self._token_count > 0:
            generation_time = self.duration - (self.first_token_time or 0.0)
            self.tokens_per_second = self._token_count / max(generation_time, 1e-6)
            AI_TPS.labels(model=self.model).observe(self.tokens_per_second)
            AI_RESPONSE_TOKENS.labels(model=self.model).observe(self._token_count)
            AI_TOKENS_TOTAL.labels(model=self.model, direction='response').inc(self._token_count)
        if self.prompt_tokens > 0:
            AI_TOKENS_TOTAL.labels(model=self.model, direction='prompt').inc(self.prompt_tokens)
        return False


def record_model_load(model: str, seconds: float) -> None:
    """Set once at startup after the warm-up call."""
    MODEL_LOAD_TIME.labels(model=model).set(seconds)
