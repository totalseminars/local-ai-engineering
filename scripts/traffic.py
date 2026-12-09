"""Generate steady traffic against the API so the Grafana dashboards (12.06) have data on screen.
    python scripts/traffic.py --rps 0.5 --minutes 10
"""
import argparse, random, time, httpx
PROMPTS = ["Explain what a GPU does in one sentence.", "List three uses of RAG.", "What is quantization?",
           "Write a haiku about latency.", "Summarize why local AI matters in two sentences."]
ap = argparse.ArgumentParser(); ap.add_argument("--base", default="http://localhost:8000")
ap.add_argument("--rps", type=float, default=0.5); ap.add_argument("--minutes", type=float, default=10)
ap.add_argument("--api-key", default=""); a = ap.parse_args()
hdr = {"X-API-Key": a.api_key} if a.api_key else {}
end = time.time() + a.minutes * 60; n = 0
with httpx.Client(timeout=120.0) as c:
    while time.time() < end:
        t0 = time.perf_counter()
        try:
            r = c.post(f"{a.base}/v1/chat/completions", headers=hdr, json={
                "model": "llama3.1:8b", "messages": [{"role": "user", "content": random.choice(PROMPTS)}],
                "max_tokens": random.choice([32, 64, 128]), "stream": False})
            n += 1; print(f"#{n} {r.status_code} {time.perf_counter()-t0:.1f}s")
        except Exception as e:  # noqa: BLE001
            print("error:", e)
        time.sleep(max(0.0, 1.0 / a.rps - (time.perf_counter() - t0)))
