# src/app/routes/models.py
import logging
import httpx
from fastapi import APIRouter, Depends, HTTPException
from src.app.config import get_settings, Settings
from src.app.models import HealthResponse, ModelsResponse, ModelInfo

router = APIRouter(tags=["Models & Health"])
logger = logging.getLogger(__name__)


@router.get("/models", response_model=ModelsResponse)
async def list_models(settings: Settings = Depends(get_settings)):
    """List available models: proxies Ollama's model list."""
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(f"{settings.ollama_base_url}/api/tags")
            response.raise_for_status()
            ollama_models = response.json().get("models", [])
        return ModelsResponse(data=[
            ModelInfo(id=m["name"]) for m in ollama_models
        ])
    except httpx.ConnectError:
        raise HTTPException(status_code=503, detail="Ollama unreachable")
    except Exception as e:
        logger.error("Failed to list models: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/models/{model_id}", response_model=ModelInfo)
async def get_model(model_id: str):
    """Get info about a specific model."""
    return ModelInfo(id=model_id)


@router.get("/health", response_model=HealthResponse)
async def health(settings: Settings = Depends(get_settings)):
    """Health check: verifies Ollama is reachable."""
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get(f"{settings.ollama_base_url}/api/tags")
            ollama_ok = r.status_code == 200
    except Exception:
        ollama_ok = False
    return HealthResponse(
        status="ok" if ollama_ok else "degraded",
        ollama_reachable=ollama_ok,
        default_model=settings.default_model,
        version=settings.api_version,
    )
