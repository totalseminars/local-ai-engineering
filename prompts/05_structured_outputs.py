# prompts/05_structured_outputs.py
# Episode 9.06 — Structured Outputs: Reliable JSON Extraction
from openai import OpenAI
from pydantic import BaseModel, ValidationError
import json, re

client = OpenAI(base_url="http://localhost:11434/v1", api_key="local")
MODEL = "llama3.1:8b"


# ── APPROACH 1: Prompt-based JSON (works with all models) ─────────────────
class ExtractedTicket(BaseModel):
    customer_name: str
    issue_category: str   # "billing" | "technical" | "account"
    priority: str         # "low" | "medium" | "high"
    summary: str
    requires_escalation: bool


def extract_ticket_v1(ticket_text: str) -> ExtractedTicket:
    """Prompt the model to output JSON. Parse and validate with Pydantic."""
    schema = ExtractedTicket.model_json_schema()
    system = f"""Extract structured information from support tickets.
Respond with ONLY valid JSON matching this schema exactly:
{json.dumps(schema, indent=2)}
Do not include any text before or after the JSON object."""
    raw = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": ticket_text},
            # Pre-fill to force JSON start (works on most models)
            {"role": "assistant", "content": "{"},
        ],
        temperature=0.0,     # Always use 0 for structured extraction
        max_tokens=512,
    ).choices[0].message.content
    # Clean up: model sometimes adds code fences
    raw = re.sub(r"^```(?:json)?\n?", "", raw.strip())
    raw = re.sub(r"\n?```$", "", raw)
    if not raw.startswith("{"):
        raw = "{" + raw   # We pre-filled with "{"
    try:
        return ExtractedTicket.model_validate_json(raw)
    except (json.JSONDecodeError, ValidationError) as e:
        raise ValueError(f"Model returned invalid JSON: {e}\nRaw: {raw}")


# ── APPROACH 2: JSON mode (Ollama native - most reliable) ─────────────────
def extract_ticket_v2(ticket_text: str) -> ExtractedTicket:
    """Use Ollama's format=json mode - guarantees valid JSON output."""
    system = """Extract support ticket information. Return JSON with these fields:
customer_name (string), issue_category (billing|technical|account),
priority (low|medium|high), summary (string, max 50 words),
requires_escalation (boolean: true if production outage or data loss)."""
    raw = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": ticket_text}],
        temperature=0.0,
        response_format={"type": "json_object"},   # Ollama JSON mode
    ).choices[0].message.content
    return ExtractedTicket.model_validate_json(raw)


# ── APPROACH 3: Retry wrapper - production-grade reliability ──────────────
from tenacity import retry, stop_after_attempt, wait_fixed


@retry(stop=stop_after_attempt(3), wait=wait_fixed(1))
def extract_ticket_reliable(ticket_text: str) -> ExtractedTicket:
    """Retry up to 3 times on parse failure. Each retry uses a stronger prompt."""
    try:
        return extract_ticket_v2(ticket_text)
    except (ValidationError, ValueError, json.JSONDecodeError):
        # Fallback to more explicit prompt on retry
        return extract_ticket_v1(ticket_text)


# ── Structured output for tables ─────────────────────────────────────────
TABLE_SYSTEM = """You are a data extraction assistant.
Extract information into a markdown table with these exact columns:
| Field | Value | Confidence |
|-------|-------|------------|
Confidence is High/Medium/Low based on how clearly the information was stated.
Output ONLY the markdown table - no other text."""


def extract_table(text: str) -> str:
    return client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": TABLE_SYSTEM},
            {"role": "user", "content": text},
        ],
        temperature=0.0,
    ).choices[0].message.content


if __name__ == "__main__":
    ticket = ("Hi, this is Sarah Johnson. Our production API integration has been "
              "returning 500 errors since this morning and customers can't check out.")
    print(extract_ticket_reliable(ticket))

    table_result = extract_table(
        "Extract from: 'Sarah (maybe Sarah Johnson?) signed up yesterday, I think around 3pm UTC'"
    )
    print(table_result)
    # | Field | Value | Confidence |
    # | Name | Sarah Johnson | Low |
    # | Event | Signup | High |
    # | Time | ~3pm UTC yesterday | Medium |
