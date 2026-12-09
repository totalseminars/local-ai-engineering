# Local AI Engineering: course repository

Everything built across the technical modules of the _Local AI Engineering_
course, as one installable repo: a Python client for a local model server, a
FastAPI service that speaks the OpenAI API, a RAG pipeline, a tool-using
agent, prompt-engineering scripts, a fine-tuning workflow, a test suite with
an LLM-as-judge evaluation framework, and a complete observability stack.

Everything runs on your own hardware. Ollama serves the models; nothing leaves
your machine.

## Chapter to directory map

| Chapter | Topic                                                                                                         | Directory                                            |
| ------- | ------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------- |
| 5       | The Python client (blocking, streaming, retries, OpenAI-compat)                                               | `local_ai_client/` (+ `local_ai_client/examples/`)   |
| 6       | FastAPI service: config, chat/health/models endpoints, SSE streaming, auth, Docker                            | `src/app/`, `docker/`                                |
| 7       | RAG: loaders, chunkers, embedders, Chroma vector store, retriever, prompt builder, evaluation                 | `rag/` (+ `src/app/routes/rag.py`)                   |
| 8       | Agents: tool registry, executor, ReAct loop, memory                                                           | `agents/` (+ `src/app/routes/agent.py`)              |
| 9       | Prompt engineering: anatomy, shot patterns, system prompts, structured outputs, chaining, injection           | `prompts/`                                           |
| 10      | Fine-tuning with Unsloth: dataset prep, training, evaluation, merge/export                                    | `finetune/`                                          |
| 11      | Testing AI systems: property assertions, mocking, RAG/agent tests, LLM-as-judge, regression, CI               | `tests/`, `ci/ci.yml`, `scripts/check_regression.py` |
| 12      | Monitoring and observability: GPU metrics, latency, JSON logging, Prometheus, Grafana, health probes, tracing | `observability/`                                     |

## Requirements

- Python 3.11
- [Ollama](https://ollama.com) (native install, or the Docker image below)
- Docker with Docker Compose v2, plus the NVIDIA Container Toolkit for GPU
  access inside containers (Ch 6, 12)
- Demo/recording machine used in the course: a single NVIDIA GPU with at least 16 GB of
  VRAM (RTX 4090 / 5090-class), Ubuntu 22.04+. Llama 3.1 8B needs roughly 6 GB of VRAM at
  4-bit, so smaller cards work for Ch 5-9 and 11-12; CPU-only inference works but is slow.
  Fine-tuning (Ch 10) needs ~10 GB VRAM and CUDA; the GPU metrics demos need an NVIDIA GPU.
  The long fine-tuning run is pre-recorded; the live segment uses a ~50-example dataset.

## Setup

```bash
# 1. Clone and create a virtual environment
git clone https://github.com/totalseminars/local-ai-engineering && cd local-ai-engineering
python3 -m venv .venv
source .venv/bin/activate          # Linux/macOS
# .venv\Scripts\activate           # Windows

# 2. Install dependencies (editable install registers the packages)
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .

# 3. Pull the models used throughout the course
ollama pull llama3.1:8b            # chat / agent / judge model
ollama pull nomic-embed-text       # embedding model for RAG (Ch 7)

# 4. Configure
cp .env.example .env               # edit values as needed
```

Verify the stack end to end:

```bash
python local_ai_client/examples/01_setup_check.py
```

### Fine-tuning dependencies (Ch 10, optional)

Unsloth and its CUDA-specific wheels are not in `requirements.txt` because they
depend on your GPU and CUDA version. See `finetune/` for the `pip install`
lines used in the course (`unsloth`, `trl`, `transformers`, `datasets`,
`peft`, `accelerate`, `bitsandbytes`, `mlflow`).

## Running the API (Ch 6)

Locally, against a native Ollama:

```bash
uvicorn src.app.main:app --host 0.0.0.0 --port 8000 --reload
```

With Docker (Ollama + API, GPU passthrough via the NVIDIA runtime):

```bash
cd docker
docker compose up --build -d
docker compose exec ollama ollama pull llama3.1:8b
docker compose logs -f ai-service
```

Smoke test:

```bash
curl http://localhost:8000/v1/health
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer key-abc123" \
  -d '{"messages":[{"role":"user","content":"Say hello"}],"max_tokens":20}'
```

The service is OpenAI-compatible: point the `openai` SDK, LangChain or
LlamaIndex at `http://localhost:8000/v1`.

## Running the tests (Ch 11)

Four levels, four cadences:

| Marker                               | What it needs                                                                          | When                   |
| ------------------------------------ | -------------------------------------------------------------------------------------- | ---------------------- |
| `pytest -m unit`                     | nothing (LLM calls are mocked via `tests/conftest.py`)                                 | every commit           |
| `pytest -m integration`              | Ollama + the API on `localhost:8000` (`AUTH_ENABLED=true`, `API_KEYS=test-key-abc123`) | every pull request     |
| `pytest -m eval`                     | Ollama with `llama3.1:8b` as the judge model                                           | nightly                |
| `python scripts/check_regression.py` | the above; fails if pass rate drops more than 5% versus `tests/baselines/`             | nightly / release gate |

```bash
pytest -m unit -q                  # fast, no GPU
pytest -m integration -q           # needs the stack running
pytest -m eval -q && python scripts/check_regression.py --suite ticket_classifier
```

The test dataset lives in `tests/data/cases.json`; add a case for every
production failure. `ci/ci.yml` is the course's CI workflow: it runs unit
tests on `ubuntu-latest`, integration tests on a self-hosted GPU runner for
pull requests, and the eval suite plus regression gate on a nightly schedule.
It does not run in this repo; copy it to `.github/workflows/ci.yml` in your own
repository to enable it (see `ci/README.md`).

## Observability stack (Ch 12)

```bash
docker compose -f observability/docker-compose.observability.yml up -d
```

| Service       | URL                                                         | Purpose                                                                         |
| ------------- | ----------------------------------------------------------- | ------------------------------------------------------------------------------- |
| ai-service    | http://localhost:8000/metrics, `/health`, `/ready`, `/live` | API with HTTP + GPU + AI metrics, health probes                                 |
| Prometheus    | http://localhost:9090                                       | metrics, `observability/prometheus/alert_rules.yml`                             |
| Grafana       | http://localhost:3000 (admin / admin)                       | provisioned dashboard: GPU health, service performance, model metrics, capacity |
| Loki          | http://localhost:3100                                       | JSON logs shipped by Promtail; filter by `correlation_id`                       |
| Tempo         | http://localhost:3200 (OTLP gRPC on 4317)                   | traces: Grafana, Explore, Tempo                                                 |
| Alertmanager  | http://localhost:9093                                       | alert routing                                                                   |
| node-exporter | http://localhost:9100                                       | host metrics                                                                    |

To instrument the API without Compose:

```python
from observability.prometheus_integration import instrument_app
from observability.tracing import setup_tracing

instrument_app(app)                                   # /metrics, GPU poller, correlation IDs, probes
setup_tracing('ai-service', 'http://localhost:4317', app=app)
```

Standalone GPU exporter: `python -m observability.gpu_metrics` (port 9101).

## Layout

```
local_ai_client/   Ch 5   LocalAIClient + example scripts
src/app/           Ch 6   FastAPI service (config, models, routes/, middleware/)
docker/            Ch 6   Dockerfile, docker-compose.yml
rag/               Ch 7   loaders, chunkers, embedders, vectorstore, retriever, prompt_builder, pipeline, evaluation
agents/            Ch 8   agent, executor, memory, react, tools/
prompts/           Ch 9   one script per episode
finetune/          Ch 10  dataset_prep, setup_model, train, run, evaluate, merge_export
tests/             Ch 11  conftest, unit tests, evaluation/, data/, integration/
observability/     Ch 12  gpu_metrics, latency, logging_config, prometheus_integration, health, tracing, configs
scripts/           Ch 11  check_regression.py (CI regression gate)
ci/                Ch 11  ci.yml: the CI workflow (copy to .github/workflows/ to enable)
```

## License

The code in this repository is released under the [MIT License](LICENSE).
Third-party tools, container images and models used in the course (for
example Ollama, Grafana and Llama 3.1) are distributed under their own
licenses.
