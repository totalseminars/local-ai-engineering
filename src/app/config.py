# src/app/config.py
import json
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        populate_by_name=True,   # Allow Settings(api_keys_raw=...) as well as the env alias
        extra="ignore",          # Ignore unknown env vars: don't raise errors
    )

    # ── Ollama / LLM settings ──────────────────────────────────────────────
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        description="Base URL for Ollama or any OpenAI-compatible server"
    )
    default_model: str = Field(
        default="llama3.1:8b",
        description="Model to use when not specified in the request"
    )
    default_temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    default_max_tokens: int = Field(default=1024, gt=0, le=32768)
    llm_timeout: float = Field(
        default=120.0,
        description="Read timeout in seconds for LLM generation"
    )
    llm_connect_timeout: float = Field(default=5.0)

    # ── API settings ───────────────────────────────────────────────────────
    api_title: str = "Local AI Service"
    api_version: str = "1.0.0"
    api_host: str = "0.0.0.0"
    api_port: int = Field(default=8000, ge=1024, le=65535)

    # ── Security ───────────────────────────────────────────────────────────
    # Declared as str: pydantic-settings JSON-decodes list[str] env vars, which
    # rejects the comma form (API_KEYS=key-abc123,key-def456). We split it ourselves.
    api_keys_raw: str = Field(
        default="",
        alias="API_KEYS",
        description="Comma-separated API keys. Empty = auth disabled."
    )
    auth_enabled: bool = Field(
        default=False,
        description="Set to True to require API key on all endpoints"
    )

    # ── CORS ───────────────────────────────────────────────────────────────
    allowed_origins_raw: str = Field(
        default="*",
        alias="ALLOWED_ORIGINS",
        description="Comma-separated CORS allowed origins. Restrict in production."
    )

    # ── RAG (Ch 7) ─────────────────────────────────────────────────────────
    rag_docs_root: str = Field(
        default="./knowledge_base",
        description="Only paths under this directory may be indexed via /rag/index"
    )

    # ── Logging ───────────────────────────────────────────────────────────
    log_level: str = Field(default="INFO")
    log_requests: bool = Field(default=True)

    @staticmethod
    def _split_csv(value: str) -> list[str]:
        """Split a comma-separated string into a list, dropping blanks."""
        if value.strip().startswith("["):          # JSON list form also accepted
            return [str(item) for item in json.loads(value)]
        return [item.strip() for item in value.split(",") if item.strip()]

    @property
    def api_keys(self) -> list[str]:
        return self._split_csv(self.api_keys_raw)

    @property
    def allowed_origins(self) -> list[str]:
        return self._split_csv(self.allowed_origins_raw)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings singleton. Call this anywhere in the app."""
    return Settings()


# ── .env file (copy to .env, fill in values) ──────────────────────────────
# .env.example (safe to commit)
# OLLAMA_BASE_URL=http://ollama:11434        # Docker Compose service name
# DEFAULT_MODEL=llama3.1:8b
# DEFAULT_TEMPERATURE=0.3
# DEFAULT_MAX_TOKENS=1024
# LLM_TIMEOUT=120.0
# AUTH_ENABLED=true
# API_KEYS=key-abc123,key-def456            # Comma-separated
# ALLOWED_ORIGINS=https://yourapp.com
# LOG_LEVEL=INFO
# LOG_REQUESTS=true

# Usage anywhere in the app:
# from src.app.config import get_settings
# settings = get_settings()
# print(settings.default_model)
