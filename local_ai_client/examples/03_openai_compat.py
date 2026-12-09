"""Episode 5.05 - The OpenAI-Compatible API Pattern."""
from openai import OpenAI

# ── Local Ollama via OpenAI client ─────────────────────────────────────────
local_client = OpenAI(
    base_url="http://localhost:11434/v1",  # Ollama's OpenAI-compatible endpoint
    api_key="ollama"                        # Any non-empty string — Ollama ignores this
)

# ── vLLM server (change only these two lines) ──────────────────────────────
# local_client = OpenAI(
#     base_url="http://your-vllm-server:8000/v1",
#     api_key="token-abc123"
# )

# ── OpenAI cloud (change only these two lines) ─────────────────────────────
# import os
# cloud_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])  # base_url defaults to OpenAI


def complete(client: OpenAI, prompt: str, model: str, system: str = "",
             temperature: float = 0.3, **kwargs) -> str:
    """Reusable completion function — works with any OpenAI-compatible client."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=1024,
        **kwargs,
    )
    return response.choices[0].message.content


# ── Getting structured JSON output ─────────────────────────────────────────
import json
from pydantic import BaseModel


class ModelInfo(BaseModel):
    name: str
    parameters: str
    vram_required_gb: float
    best_use_case: str


def get_structured(client: OpenAI, model: str, prompt: str, schema: type) -> dict:
    """Request JSON output and validate against a Pydantic schema."""
    system = f"""You are a helpful assistant. Always respond with valid JSON matching this schema:
{json.dumps(schema.model_json_schema(), indent=2)}
Respond with ONLY the JSON object, no other text."""
    # temperature 0 + JSON mode: deterministic, and Ollama constrains the output to valid JSON
    raw = complete(client, prompt, model, system, temperature=0,
                   response_format={"type": "json_object"})
    # Strip markdown code fences if present (belt and braces: JSON mode should never emit them)
    clean = raw.strip().removeprefix('```json').removeprefix('```').removesuffix('```').strip()
    return schema.model_validate_json(clean)


if __name__ == "__main__":
    # Usage with local Ollama
    result = complete(
        client=local_client,
        prompt="What are the key differences between GGUF and safetensors?",
        model="llama3.1:8b",
        system="You are a helpful AI engineering assistant. Be precise and technical."
    )
    print(result)

    info = get_structured(
        local_client,
        "llama3.1:8b",
        "Describe the Llama 3.1 8B model",
        ModelInfo
    )
    print(f"Model: {info.name}, VRAM: {info.vram_required_gb}GB")
