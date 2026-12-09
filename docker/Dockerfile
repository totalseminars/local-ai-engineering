# ── Dockerfile ─────────────────────────────────────────────────────────────
# Multi-stage build: build stage installs deps, runtime stage is lean
FROM python:3.12-slim AS builder
WORKDIR /build

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

FROM python:3.12-slim AS runtime
WORKDIR /app
# Note: curl is needed at runtime for the HEALTHCHECK below (the course only installed it in the builder stage)
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /root/.local /root/.local
ENV PATH=/root/.local/bin:$PATH

# Copy application source
# Note: the service imports the Ch 5 client and the Ch 7/8/12 packages, not just src/
COPY src/ ./src/
COPY local_ai_client/ ./local_ai_client/
COPY rag/ ./rag/
COPY agents/ ./agents/
COPY observability/ ./observability/

# Non-root user for security
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

# Health check: Docker monitors this
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

EXPOSE 8000
CMD ["uvicorn", "src.app.main:app", \
     "--host", "0.0.0.0", "--port", "8000", \
     "--workers", "1", "--log-level", "info"]
