# src/app/main.py
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from src.app.config import get_settings
from src.app.routes import chat, models as models_router, sse as sse_router
from src.app.middleware.auth import APIKeyMiddleware
from src.app.middleware.logging import RequestLoggingMiddleware

# Optional routers from later chapters (Ch 7 RAG, Ch 8 agents).
# The app still starts if those modules are not present.
try:
    from src.app.routes import rag as rag_router
except ImportError:  # pragma: no cover
    rag_router = None
try:
    from src.app.routes import agent as agent_router
except ImportError:  # pragma: no cover
    agent_router = None

settings = get_settings()

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events."""
    logger.info("Starting Local AI Service v%s", settings.api_version)
    logger.info("Default model: %s", settings.default_model)
    logger.info("Ollama URL: %s", settings.ollama_base_url)
    logger.info("Auth enabled: %s", settings.auth_enabled)
    yield
    logger.info("Shutting down Local AI Service")


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.api_title,
        version=settings.api_version,
        description="Local AI inference service with OpenAI-compatible API",
        lifespan=lifespan,
    )

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type"],
    )

    # Custom middleware (order matters: the LAST add_middleware is the OUTERMOST).
    # Logging is added last so it wraps auth: a request rejected with 401 by
    # APIKeyMiddleware still passes back through the logger and gets an access line.
    if settings.auth_enabled:
        app.add_middleware(APIKeyMiddleware)
    app.add_middleware(RequestLoggingMiddleware)

    # Routers
    app.include_router(chat.router, prefix="/v1")
    app.include_router(models_router.router, prefix="/v1")
    app.include_router(sse_router.router, prefix="/v1")      # Episode 6.05: explicit SSE generator
    # Note: the course's Dockerfile, compose healthcheck, auth EXCLUDED_PATHS and curl
    # examples all target /health, but the router is mounted under /v1. Expose /health at the
    # root as well so those work without an API key.
    app.add_api_route("/health", models_router.health, methods=["GET"], include_in_schema=False)
    if rag_router is not None and hasattr(rag_router, "router"):
        app.include_router(rag_router.router, prefix="/v1")
    if agent_router is not None and hasattr(agent_router, "router"):
        app.include_router(agent_router.router, prefix="/v1")

    return app


app = create_app()
