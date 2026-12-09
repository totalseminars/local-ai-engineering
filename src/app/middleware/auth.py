# src/app/middleware/auth.py
import logging
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from src.app.config import get_settings

logger = logging.getLogger(__name__)

# Paths that bypass auth: health checks and model listing
EXCLUDED_PATHS = {"/health", "/v1/models", "/docs", "/openapi.json", "/redoc"}


class APIKeyMiddleware(BaseHTTPMiddleware):
    """Validate Bearer token API key on all non-excluded endpoints."""

    async def dispatch(self, request: Request, call_next):
        # Skip auth for excluded paths and OPTIONS (CORS preflight)
        if request.url.path in EXCLUDED_PATHS or request.method == "OPTIONS":
            return await call_next(request)

        settings = get_settings()
        if not settings.auth_enabled or not settings.api_keys:
            return await call_next(request)

        # Extract Bearer token
        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer "):
            return JSONResponse(
                status_code=401,
                content={"error": {
                    "message": "Missing or invalid Authorization header. "
                               "Expected: Authorization: Bearer <api-key>",
                    "type": "authentication_error",
                    "code": "invalid_api_key",
                }},
                headers={"WWW-Authenticate": "Bearer"},
            )

        token = auth_header[len("Bearer "):]
        if token not in settings.api_keys:
            logger.warning(
                "Invalid API key attempt from %s",
                request.client.host if request.client else "unknown"
            )
            return JSONResponse(
                status_code=401,
                content={"error": {
                    "message": "Invalid API key.",
                    "type": "authentication_error",
                    "code": "invalid_api_key",
                }},
            )

        logger.debug("Authenticated request from %s", request.client.host)
        return await call_next(request)


# ── Testing auth with curl ─────────────────────────────────────────────────
# Without key (returns 401)
# curl http://localhost:8000/v1/chat/completions -X POST \
#   -H "Content-Type: application/json" \
#   -d '{"messages":[{"role":"user","content":"hello"}]}'
# With valid key (returns 200)
# curl http://localhost:8000/v1/chat/completions -X POST \
#   -H "Authorization: Bearer key-abc123" \
#   -H "Content-Type: application/json" \
#   -d '{"messages":[{"role":"user","content":"hello"}]}'
# Health check (no key needed)
# curl http://localhost:8000/health
