"""Recording-day pre-flight: checks every demo dependency end to end and prints PASS/FAIL per step.

Run from the repo root with the venv active:
    python scripts/preflight.py            # everything except fine-tuning and the Compose stacks
    python scripts/preflight.py --api      # also hit the FastAPI service on localhost:8000
Exit code is non-zero if any required step fails.
"""
from __future__ import annotations
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
RESULTS: list[tuple[str, bool, str]] = []

def step(name, fn, required=True):
    t0 = time.perf_counter()
    try:
        detail = fn() or ""
        ok = True
    except Exception as e:  # noqa: BLE001
        detail, ok = f"{type(e).__name__}: {e}", False
    dt = time.perf_counter() - t0
    RESULTS.append((name, ok or not required, detail))
    print(f"[{'PASS' if ok else ('WARN' if not required else 'FAIL')}] {name} ({dt:.1f}s) {detail}")

def check_python():
    v = sys.version_info
    assert v >= (3, 11), f"Python {v.major}.{v.minor} < 3.11"
    return f"Python {v.major}.{v.minor}.{v.micro}"

def check_nvidia():
    if not shutil.which("nvidia-smi"):
        raise RuntimeError("nvidia-smi not found (CPU-only box: Ch 10 and 12.02 demos will not run)")
    out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True).stdout.strip()
    return out

def check_ollama():
    import httpx
    r = httpx.get("http://localhost:11434/api/tags", timeout=5.0); r.raise_for_status()
    names = [m["name"] for m in r.json().get("models", [])]
    missing = [m for m in ("llama3.1:8b", "nomic-embed-text:latest") if not any(n.startswith(m.split(":")[0]) for n in names)]
    assert not missing, f"missing models: {missing} — run: ollama pull llama3.1:8b && ollama pull nomic-embed-text"
    return f"models: {', '.join(names)}"

def check_client():
    from local_ai_client import LocalAIClient
    c = LocalAIClient()
    reply = c.complete("Reply with exactly the word OK.", max_tokens=5)
    assert reply.strip(), "empty reply"
    toks = list(c.stream("Count from 1 to 5, digits only.", max_tokens=20))
    return f"complete='{reply.strip()[:20]}', stream={len(toks)} tokens"

def check_structured_json():
    from openai import OpenAI
    client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
    r = client.chat.completions.create(model="llama3.1:8b", temperature=0,
        messages=[{"role": "user", "content": 'Return ONLY JSON: {"ok": true, "n": 3}'}],
        response_format={"type": "json_object"})
    data = json.loads(r.choices[0].message.content)
    return f"json ok: {data}"

def check_tool_calling():
    from openai import OpenAI
    from agents.tool_calling_demo import tools
    client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
    r = client.chat.completions.create(model="llama3.1:8b", tools=tools, tool_choice="auto",
        messages=[{"role": "user", "content": "What's the weather in Tokyo?"}])
    tc = r.choices[0].message.tool_calls
    assert tc, "model did not call the tool (8.03 demo needs a function-calling model)"
    return f"tool_call={tc[0].function.name}({tc[0].function.arguments})"

def check_rag():
    from rag.pipeline import RAGPipeline
    from local_ai_client import LocalAIClient
    kb = Path(os.environ.get("RAG_DOCS_ROOT", "./knowledge_base"))
    assert kb.exists() and any(kb.iterdir()), f"{kb} is empty — put a few .md/.txt/.pdf files there"
    p = RAGPipeline(persist_dir="./chroma_db_preflight")
    n = p.index(str(kb))
    out = p.query("What is this knowledge base about?", LocalAIClient())
    assert out["answer"].strip(), "empty RAG answer"
    return f"indexed {n} chunks; answer='{out['answer'].strip()[:60]}…'; sources={len(out.get('sources', []))}"

def check_agent():
    from openai import OpenAI
    from agents.agent import Agent
    from agents.tools.practical import registry
    client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
    a = Agent(registry=registry, client=client, max_iterations=4)
    res = a.run("What is 17 * 23? Use the calculator tool.")
    assert "391" in str(res.answer), f"unexpected answer: {res.answer}"
    return f"answer='{res.answer.strip()[:40]}', steps={len(res.steps)}"

def check_api():
    import httpx
    base = "http://localhost:8000"
    r = httpx.get(f"{base}/health", timeout=5.0); r.raise_for_status()
    r2 = httpx.post(f"{base}/v1/chat/completions", timeout=120.0,
                    json={"model": "llama3.1:8b", "messages": [{"role": "user", "content": "Say hi"}], "max_tokens": 8})
    r2.raise_for_status()
    return f"health={r.json().get('status')}, chat={r2.status_code}"

def check_docker():
    if not shutil.which("docker"):
        raise RuntimeError("docker not found")
    out = subprocess.run(["docker", "info", "--format", "{{.Runtimes}}"], capture_output=True, text=True).stdout
    return "nvidia runtime present" if "nvidia" in out else "docker ok (NVIDIA runtime NOT detected — GPU inside containers will not work)"

def check_unsloth():
    import importlib
    for m in ("unsloth", "trl", "transformers", "datasets", "mlflow"):
        importlib.import_module(m)
    return "unsloth/trl/transformers/datasets/mlflow importable"

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--api", action="store_true"); args = ap.parse_args()
    step("Python >= 3.11", check_python)
    step("NVIDIA GPU visible", check_nvidia, required=False)
    step("Ollama reachable + models pulled", check_ollama)
    step("Ch 5  LocalAIClient complete + stream", check_client)
    step("Ch 5/9 structured JSON output", check_structured_json)
    step("Ch 8  native tool calling", check_tool_calling)
    step("Ch 7  RAG index + query (knowledge_base/)", check_rag)
    step("Ch 8  agent loop with calculator", check_agent)
    step("Docker + NVIDIA runtime", check_docker, required=False)
    step("Ch 10 fine-tuning libs importable", check_unsloth, required=False)
    if args.api:
        step("Ch 6  FastAPI /health + /v1/chat/completions", check_api)
    failed = [n for n, ok, _ in RESULTS if not ok]
    print("\n" + ("ALL REQUIRED STEPS PASSED" if not failed else "FAILED: " + ", ".join(failed)))
    sys.exit(1 if failed else 0)
