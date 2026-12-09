# observability/health.py
"""
Health Checks: Three Probe Types (Module 12.07).

/health  comprehensive status for monitoring dashboards (Ollama, GPU, latency)
/ready   Kubernetes readiness: remove from the load balancer if Ollama is down
/live    Kubernetes liveness: restart ONLY if the process itself is dead

Kubernetes deployment probes:
    startupProbe:   /live   failureThreshold: 12  periodSeconds: 5    (60s budget for model loading)
    readinessProbe: /ready  failureThreshold: 3   periodSeconds: 10
    livenessProbe:  /live   failureThreshold: 3   periodSeconds: 30

Mount on the Module 06 app:
    from observability.health import router as health_router
    app.include_router(health_router)
"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Literal
import httpx, time, asyncio

from observability.latency import REQUEST_LATENCY, TTFT_LATENCY

router = APIRouter(tags=["Health"])

_START_TIME = time.time()
VERSION = "1.0.0"
VRAM_DEGRADED_PERCENT = 90.0      # matches the Grafana threshold line
LATENCY_DEGRADED_P95_S = 5.0      # p95 above this: degraded, not down


def mark_started() -> None:
    """Reset the uptime clock (call from the app lifespan)."""
    global _START_TIME
    _START_TIME = time.time()


def uptime() -> float:
    return round(time.time() - _START_TIME, 1)


# ── Models ─────────────────────────────────────────────────────────────────────
class ComponentHealth(BaseModel):
    name: str
    status: Literal["ok", "degraded", "error"]
    latency_ms: float | None = None
    detail: str = ""
    data: dict = {}


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded", "error"]
    version: str = VERSION
    uptime_s: float
    components: dict[str, ComponentHealth]
    latency: dict = {}


# ── Component checks ───────────────────────────────────────────────────────────
async def check_ollama(base_url: str, model: str | None = None,
                       timeout: float = 3.0) -> ComponentHealth:
    """Is Ollama reachable, and (if given) is the model pulled?"""
    start = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            r = await client.get(f"{base_url}/api/tags")
        latency_ms = (time.perf_counter() - start) * 1000
        if r.status_code != 200:
            return ComponentHealth(name="ollama", status="error", latency_ms=latency_ms,
                                   detail=f"HTTP {r.status_code}")
        models = [m.get("name", "") for m in r.json().get("models", [])]
        if model and not any(m == model or m.split(":")[0] == model.split(":")[0] for m in models):
            return ComponentHealth(name="ollama", status="degraded", latency_ms=latency_ms,
                                   detail=f"model {model} not pulled", data={"models": models})
        return ComponentHealth(name="ollama", status="ok", latency_ms=latency_ms,
                               data={"models": models})
    except Exception as e:
        return ComponentHealth(name="ollama", status="error",
                               latency_ms=(time.perf_counter() - start) * 1000,
                               detail=f"{type(e).__name__}: {e}")


def check_gpu() -> ComponentHealth:
    """VRAM headroom from the GPU collector. No GPU is degraded, not an error."""
    try:
        from observability.gpu_metrics import GPUCollector
        collector = GPUCollector()
        if not collector.available:
            return ComponentHealth(name="gpu", status="degraded", detail="no NVIDIA GPU available")
        samples = collector.collect()
        collector.shutdown()
        worst = max(samples, key=lambda m: m.vram_percent)
        data = {f"gpu{m.gpu_index}": {"name": m.gpu_name,
                                      "vram_percent": round(m.vram_percent, 1),
                                      "utilization_percent": m.utilization_percent,
                                      "temperature_celsius": m.temperature_celsius}
                for m in samples}
        if worst.vram_percent > 95:
            return ComponentHealth(name="gpu", status="error", detail="VRAM > 95%: OOM imminent", data=data)
        if worst.vram_percent > VRAM_DEGRADED_PERCENT:
            return ComponentHealth(name="gpu", status="degraded", detail="VRAM > 90%", data=data)
        return ComponentHealth(name="gpu", status="ok", data=data)
    except Exception as e:
        return ComponentHealth(name="gpu", status="degraded", detail=f"{type(e).__name__}: {e}")


def check_latency() -> ComponentHealth:
    """In-process p50/p95/p99 from RollingStats: no Prometheus query needed."""
    summary = REQUEST_LATENCY.summary()
    data = {"request": summary.to_dict(), "ttft": TTFT_LATENCY.summary().to_dict()}
    if summary.count == 0:
        return ComponentHealth(name="latency", status="ok", detail="no requests yet", data=data)
    if summary.p95 > LATENCY_DEGRADED_P95_S:
        return ComponentHealth(name="latency", status="degraded",
                               detail=f"p95 {summary.p95:.1f}s > {LATENCY_DEGRADED_P95_S}s", data=data)
    return ComponentHealth(name="latency", status="ok", data=data)


def _settings():
    from src.app.config import get_settings
    return get_settings()


# ── Endpoints ──────────────────────────────────────────────────────────────────
@router.get("/health", response_model=HealthResponse)
async def health():
    """Comprehensive status (monitoring dashboards)."""
    settings = _settings()
    ollama, gpu, latency = await asyncio.gather(
        check_ollama(settings.ollama_base_url, settings.default_model),
        asyncio.to_thread(check_gpu),
        asyncio.to_thread(check_latency),
    )
    components = {c.name: c for c in [ollama, gpu, latency]}
    if any(c.status == "error" for c in components.values()):
        status = "error" if ollama.status == "error" else "degraded"
    else:
        status = "ok" if all(c.status == "ok" for c in components.values()) else "degraded"
    return HealthResponse(
        status=status,
        version=getattr(settings, "api_version", VERSION),
        uptime_s=uptime(),
        components=components,
        latency=latency.data,
    )


@router.get("/ready")
async def ready():
    """Kubernetes readiness probe: 503 removes this pod from the load balancer."""
    settings = _settings()
    ollama = await check_ollama(settings.ollama_base_url, settings.default_model)
    if ollama.status == "error":
        raise HTTPException(503, f"Ollama not available: {ollama.detail}")
    if ollama.status == "degraded":
        raise HTTPException(503, f"Model not loaded: {ollama.detail}")
    return {"status": "ready", "model": settings.default_model}


@router.get("/live")
async def live():
    """Kubernetes liveness probe: process alive only, no external dependencies."""
    return {"status": "alive", "uptime_s": uptime()}
