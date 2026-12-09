# observability/tracing.py
"""
Distributed Tracing: OpenTelemetry (Module 12.08).

Auto-instrument FastAPI and httpx. Manual spans for LLM calls, RAG retrieval,
embedding. Traces answer "where did the time go?" for slow requests.

    pip install opentelemetry-api opentelemetry-sdk \\
                opentelemetry-exporter-otlp-proto-grpc \\
                opentelemetry-instrumentation-fastapi \\
                opentelemetry-instrumentation-httpx

    tracer = setup_tracing(service='ai-service', endpoint='http://tempo:4317')

View in Grafana Tempo: http://localhost:3000 -> Explore -> Tempo
"""
import os
import logging
from contextlib import contextmanager

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.resources import Resource, SERVICE_NAME
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor

logger = logging.getLogger(__name__)

_tracer: trace.Tracer | None = None


def setup_tracing(service: str = 'ai-service',
                  endpoint: str | None = None,
                  app=None) -> trace.Tracer:
    """
    Initialize the OpenTelemetry SDK with an OTLP exporter pointed at Tempo.
    Call once at startup. Pass `app` to instrument a specific FastAPI app
    (recommended); without it the global FastAPI instrumentation is used.
    """
    global _tracer
    endpoint = endpoint or os.getenv('OTEL_EXPORTER_OTLP_ENDPOINT', 'http://tempo:4317')
    provider = TracerProvider(resource=Resource.create({SERVICE_NAME: service}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint, insecure=True)))
    trace.set_tracer_provider(provider)
    if app is not None:
        FastAPIInstrumentor.instrument_app(app)      # Auto-spans for this app's HTTP requests
    else:
        FastAPIInstrumentor().instrument()           # Auto-spans for all HTTP requests
    HTTPXClientInstrumentor().instrument()           # Auto-spans for Ollama API calls
    _tracer = trace.get_tracer(service)
    logger.info("Tracing enabled: service=%s endpoint=%s", service, endpoint)
    return _tracer


def get_tracer() -> trace.Tracer:
    """The tracer from setup_tracing(); a no-op tracer if tracing was never set up."""
    return _tracer or trace.get_tracer('ai-service')


@contextmanager
def llm_span(model: str, prompt_tokens: int | None = None, stage: str = 'llm.generate'):
    """Manual span for one LLM call. Set llm.response_tokens on the yielded span at the end."""
    with get_tracer().start_as_current_span(stage) as span:
        span.set_attribute('llm.model', model)
        if prompt_tokens is not None:
            span.set_attribute('llm.prompt_tokens', prompt_tokens)
        yield span


# ── Manual spans for RAG operations ────────────────────────────────────────────
def traced_rag_query(question: str, llm_client, pipeline) -> dict:
    """
    RAG query with one span per stage: embed -> retrieve -> prompt -> generate.
    Same return shape as RAGPipeline.query().
    """
    tracer = get_tracer()
    with tracer.start_as_current_span('rag.full_query') as span:
        span.set_attribute('query.length', len(question))
        with tracer.start_as_current_span('rag.retrieve') as retrieve_span:
            with tracer.start_as_current_span('embedding.encode') as embed_span:
                vector = pipeline.embedder.embed(question)
                embed_span.set_attribute('embedding.model', getattr(pipeline.embedder, 'model', 'custom'))
                embed_span.set_attribute('embedding.dimension', len(vector))
            if hasattr(pipeline.store, 'query_from_vector'):
                retrieved = pipeline.store.query_from_vector(vector, top_k=pipeline.retriever.top_k)
            else:
                # Module 07's VectorStore embeds internally: go through the Retriever
                retrieved = pipeline.retriever.retrieve(question)
            retrieve_span.set_attribute('retrieval.count', len(retrieved))
            retrieve_span.set_attribute('retrieval.top_score', retrieved[0]['score'] if retrieved else 0.0)
        with tracer.start_as_current_span('rag.build_prompt'):
            prompt = pipeline.prompt_builder.build(
                query=question,
                retrieved_chunks=retrieved,
                template=pipeline.prompt_template,
            )
            messages = prompt.to_messages()
        with tracer.start_as_current_span('llm.generate') as llm_span_:
            llm_span_.set_attribute('llm.model', getattr(llm_client, 'model', 'unknown'))
            llm_span_.set_attribute('llm.prompt_chars', sum(len(m['content']) for m in messages))
            answer = llm_client.complete(
                prompt=messages[-1]['content'],
                history=messages[:-1],
            )
            llm_span_.set_attribute('llm.response_chars', len(answer))
        span.set_attribute('rag.sources', ', '.join(prompt.sources))
        return {
            'answer': answer,
            'sources': prompt.sources,
            'chunks_retrieved': len(retrieved),
            'top_score': retrieved[0]['score'] if retrieved else 0.0,
        }
