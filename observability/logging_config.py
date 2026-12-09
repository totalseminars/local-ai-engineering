# observability/logging_config.py
"""
Structured JSON Logging (Module 12.04).

Every log line is JSON. Every request carries a correlation_id. Every LLM
call logs model, tokens, duration, TPS. Errors log full context plus a hash
of the prompt (never the prompt itself).

    setup_logging(level='INFO')
    app.add_middleware(CorrelationIDMiddleware)
    log_llm_call(logger, model='llama3.1:8b', prompt_tokens=342,
                 response_tokens=187, duration_ms=4231.5)

Example JSON log output:
    {"timestamp": "...", "level": "info", "logger": "app.routes.chat",
     "message": "llm_call", "correlation_id": "a3f9b2c1",
     "event": "llm_call", "model": "llama3.1:8b",
     "prompt_tokens": 342, "response_tokens": 187,
     "duration_ms": 4231.5, "tokens_per_second": 44.2}
"""
import logging, json, time, uuid, hashlib, sys
from datetime import datetime, timezone
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
import contextvars

# The contextvar is the key: it flows through route handlers, background
# tasks and the LLM client without being passed explicitly.
correlation_id_var: contextvars.ContextVar[str] = contextvars.ContextVar('correlation_id')


def get_correlation_id() -> str:
    return correlation_id_var.get('unknown')


# ── Formatter ──────────────────────────────────────────────────────────────────
class JSONFormatter(logging.Formatter):
    """One JSON object per line with a consistent field set."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            'timestamp':      datetime.now(timezone.utc).isoformat(),
            'level':          record.levelname.lower(),
            'logger':         record.name,
            'message':        record.getMessage(),
            'correlation_id': correlation_id_var.get('unknown'),
            **getattr(record, 'extra_fields', {}),
        }
        if record.exc_info:
            payload['exception'] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def setup_logging(level: str = 'INFO', stream=None) -> None:
    """Route the root logger through JSONFormatter (replaces existing handlers)."""
    handler = logging.StreamHandler(stream or sys.stdout)
    handler.setFormatter(JSONFormatter())
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level.upper())
    # Quiet noisy libraries; the JSON stream is for our events
    for noisy in ('uvicorn.access', 'httpx', 'httpcore'):
        logging.getLogger(noisy).setLevel('WARNING')


# ── Correlation ID middleware: assigns a UUID to every request ─────────────────
class CorrelationIDMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        cid = request.headers.get('X-Correlation-ID') or uuid.uuid4().hex[:8]
        token = correlation_id_var.set(cid)
        request.state.correlation_id = cid
        start = time.perf_counter()
        try:
            response = await call_next(request)
            response.headers['X-Correlation-ID'] = cid
            logging.getLogger('app.request').info(
                'request',
                extra={'extra_fields': {
                    'event': 'request',
                    'method': request.method,
                    'path': request.url.path,
                    'status_code': response.status_code,
                    'duration_ms': round((time.perf_counter() - start) * 1000, 2),
                }})
            return response
        except Exception:
            logging.getLogger('app.request').exception(
                'request_failed',
                extra={'extra_fields': {'event': 'request_failed',
                                        'method': request.method,
                                        'path': request.url.path}})
            raise
        finally:
            correlation_id_var.reset(token)   # after logging, so every line carries the ID


# ── Structured event helpers ───────────────────────────────────────────────────
def log_event(logger: logging.Logger, event: str, level: int = logging.INFO, **fields) -> None:
    """Emit a structured event: fields land at the top level of the JSON line."""
    logger.log(level, event, extra={'extra_fields': {'event': event, **fields}})


def prompt_hash(prompt: str) -> str:
    """Stable identifier for a prompt without logging its content."""
    return hashlib.sha256(prompt.encode()).hexdigest()[:16]


def log_llm_call(logger: logging.Logger, model: str, prompt_tokens: int,
                 response_tokens: int, duration_ms: float, **extra) -> None:
    """Structured event for every LLM interaction."""
    tps = response_tokens / (duration_ms / 1000.0) if duration_ms > 0 else 0.0
    log_event(logger, 'llm_call',
              model=model,
              prompt_tokens=prompt_tokens,
              response_tokens=response_tokens,
              duration_ms=round(duration_ms, 2),
              tokens_per_second=round(tps, 2),
              **extra)


def log_llm_error(logger: logging.Logger, model: str, prompt: str, error: Exception,
                  duration_ms: float = 0.0, **extra) -> None:
    """Error with full context + prompt hash (never the prompt itself)."""
    log_event(logger, 'llm_error', level=logging.ERROR,
              model=model,
              error_type=type(error).__name__,
              error=str(error),
              prompt_hash=prompt_hash(prompt),
              prompt_chars=len(prompt),
              duration_ms=round(duration_ms, 2),
              **extra)
