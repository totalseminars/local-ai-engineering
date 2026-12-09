# observability/prometheus_integration.py
"""
Prometheus Integration (Module 12.05).

prometheus-fastapi-instrumentator handles the HTTP layer automatically:
request count, duration histogram, size, error rate by path/method. The
custom GPU + AI gauges/histograms (gpu_metrics.py, latency.py) are layered
on top and exposed on the same /metrics endpoint.

    uvicorn --factory observability.prometheus_integration:create_app --host 0.0.0.0 --port 8000
"""
import logging
import time
from contextlib import asynccontextmanager

from prometheus_fastapi_instrumentator import Instrumentator
from prometheus_client import make_asgi_app, REGISTRY, CollectorRegistry
from fastapi import FastAPI

from observability.gpu_metrics import GPUCollector, start_gpu_metrics_poller
from observability.latency import record_model_load          # noqa: F401  (registers AI metrics)
from observability.logging_config import CorrelationIDMiddleware, setup_logging
from observability.health import router as health_router, mark_started

logger = logging.getLogger(__name__)

# Endpoints that must not pollute the HTTP metrics (scrapers and probes)
EXCLUDED_HANDLERS = ['/metrics', '/health', '/ready', '/live']


def instrument_app(app: FastAPI, gpu_poll_interval: float = 15.0,
                   registry: CollectorRegistry = REGISTRY) -> Instrumentator:
    """
    Bolt observability onto an existing FastAPI app:
    auto HTTP metrics + /metrics endpoint + GPU poller + correlation IDs + probes.
    """
    instrumentator = Instrumentator(
        excluded_handlers=EXCLUDED_HANDLERS,
        should_group_status_codes=False,
        registry=registry,
    )
    instrumentator.instrument(app).expose(app, endpoint='/metrics', include_in_schema=False)
    app.add_middleware(CorrelationIDMiddleware)
    app.include_router(health_router)

    @app.on_event('startup')
    async def _start_observability():
        setup_logging()
        mark_started()
        start_gpu_metrics_poller(GPUCollector(), interval=gpu_poll_interval)

    return instrumentator


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: logging, GPU poller, model warm-up timing. Shutdown: nothing to clean up."""
    setup_logging()
    mark_started()
    start_gpu_metrics_poller(GPUCollector(), interval=15.0)
    load_start = time.perf_counter()
    try:
        from src.app.config import get_settings
        settings = get_settings()
        record_model_load(settings.default_model, time.perf_counter() - load_start)
    except Exception as e:                      # settings unavailable: metrics still work
        logger.warning("Model load metric not recorded: %s", e)
    logger.info("Observability ready")
    yield


def create_app() -> FastAPI:
    app = FastAPI(title="Local AI Service", version="1.0.0", lifespan=lifespan)
    # Auto HTTP metrics: request count, duration, size by path/method
    Instrumentator(
        excluded_handlers=['/metrics', '/health', '/ready', '/live']
    ).instrument(app).expose(app, endpoint='/metrics')
    app.add_middleware(CorrelationIDMiddleware)
    app.include_router(health_router)

    # The Module 06 API surface, mounted under /v1 as in src/app/main.py
    from src.app.routes import chat, models as models_router
    app.include_router(chat.router, prefix="/v1")
    app.include_router(models_router.router, prefix="/v1")
    try:
        from src.app.routes import rag as rag_router, agent as agent_router
        app.include_router(rag_router.router, prefix="/v1")
        app.include_router(agent_router.router, prefix="/v1")
    except ImportError as e:                     # Modules 07/08 routes are optional
        logger.warning("Optional routers not mounted: %s", e)
    return app


def mount_metrics(app: FastAPI, registry: CollectorRegistry = REGISTRY, path: str = '/metrics') -> None:
    """
    Alternative to Instrumentator.expose(): mount the raw prometheus_client
    ASGI app. Use when you only want the custom GPU/AI metrics, not HTTP ones.
    """
    app.mount(path, make_asgi_app(registry=registry))
