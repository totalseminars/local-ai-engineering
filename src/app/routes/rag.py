# src/app/routes/rag.py
# FastAPI integration: add to routes/ in the Module 06 service
from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from src.app.config import get_settings, Settings
from local_ai_client import LocalAIClient
from rag.pipeline import RAGPipeline

router = APIRouter(tags=["RAG"])

# Module-level pipeline: created once at startup
_rag_pipeline: RAGPipeline | None = None


def get_rag_pipeline() -> RAGPipeline:
    global _rag_pipeline
    if _rag_pipeline is None:
        _rag_pipeline = RAGPipeline(
            collection_name="rag_documents",
            persist_dir="./chroma_db",
        )
    return _rag_pipeline


class RAGRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4096)
    top_k: int = Field(default=5, ge=1, le=20)
    template: str = Field(default="standard", pattern="^(standard|citation)$")


class RAGResponse(BaseModel):
    answer: str
    sources: list[str]
    chunks_retrieved: int
    top_score: float


@router.post("/rag/chat", response_model=RAGResponse)
async def rag_chat(
    request: RAGRequest,
    settings: Settings = Depends(get_settings),
):
    pipeline = get_rag_pipeline()

    llm_client = LocalAIClient(
        base_url=f"{settings.ollama_base_url}/v1",
        model=settings.default_model,
    )
    try:
        # Pass per-request options through instead of mutating the shared pipeline
        # (concurrent requests would otherwise overwrite each other's settings).
        result = pipeline.query(
            request.question, llm_client,
            top_k=request.top_k, template=request.template,
        )
        return RAGResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e))


@router.post("/rag/index")
async def index_documents(
    directory: str | None = None,
    settings: Settings = Depends(get_settings),
):
    # Only allow paths inside the configured docs root: an unrestricted
    # `directory` would let a caller index any file on the server.
    docs_root = Path(settings.rag_docs_root).resolve()
    target = (docs_root / directory).resolve() if directory else docs_root
    if not target.is_relative_to(docs_root):
        raise HTTPException(status_code=400, detail="directory must be inside the docs root")
    if not target.exists():
        raise HTTPException(status_code=404, detail=f"{target} not found")

    pipeline = get_rag_pipeline()
    n = pipeline.index(str(target))
    return {"indexed_chunks": n, "total_in_store": pipeline.store.count()}
