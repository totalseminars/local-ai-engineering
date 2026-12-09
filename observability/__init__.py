# observability/__init__.py
"""
Module 12: Monitoring & Observability for the local AI service.

Four layers, each answering a different operational question:
  - gpu_metrics.py            GPU telemetry via pynvml -> Prometheus gauges
  - latency.py                TTFT, tokens/sec, p50/p95/p99 via Prometheus histograms
  - logging_config.py         Structured JSON logging + correlation IDs
  - prometheus_integration.py FastAPI instrumentator + /metrics
  - health.py                 /health, /ready, /live probes
  - tracing.py                OpenTelemetry spans (FastAPI, httpx, RAG stages)

Modules are imported explicitly (nothing is imported here) so that pulling in
one layer never drags in pynvml or the OpenTelemetry SDK.
"""
