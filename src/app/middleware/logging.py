# src/app/middleware/logging.py
import time, logging
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from src.app.config import get_settings

logger = logging.getLogger("access")


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Log every request with method, path, status, and duration."""

    async def dispatch(self, request: Request, call_next):
        if not get_settings().log_requests:
            return await call_next(request)

        start = time.perf_counter()
        response = await call_next(request)
        duration_ms = (time.perf_counter() - start) * 1000

        logger.info(
            "%s %s %s %.1fms | %s",
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
            request.headers.get("user-agent", "-")[:50],
        )
        return response
