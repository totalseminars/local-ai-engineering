# prompts/06_chaining.py
# Episode 9.07 — Prompt Chaining & Context Management
from openai import OpenAI

client = OpenAI(base_url="http://localhost:11434/v1", api_key="local")
MODEL = "llama3.1:8b"


# ── PROMPT CHAINING: multi-step pipeline ─────────────────────────────────
def analyze_document_pipeline(document: str) -> dict:
    """
    3-step chain: extract key points → assess sentiment → write executive summary.
    Each step uses the output of the previous step.
    """
    # Step 1: Extract key points (focused, fast, low temperature)
    key_points_raw = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content":
             "Extract the 5 most important factual points from this document. "
             "Return as a numbered list. Be concise - one sentence per point."},
            {"role": "user", "content": document},
        ],
        temperature=0.0, max_tokens=512,
    ).choices[0].message.content
    print(f"Step 1 complete: {len(key_points_raw)} chars extracted")

    # Step 2: Assess sentiment/tone (uses step 1 output)
    sentiment_raw = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content":
             "Assess the overall tone of these key points. "
             'Return JSON: {"sentiment": "positive|neutral|negative|mixed", '
             '"confidence": 0.0-1.0, "reasoning": "one sentence"}'},
            {"role": "user", "content": key_points_raw},
        ],
        temperature=0.0, max_tokens=256,
        response_format={"type": "json_object"},
    ).choices[0].message.content
    import json
    sentiment = json.loads(sentiment_raw)
    print(f"Step 2 complete: sentiment={sentiment['sentiment']}")

    # Step 3: Executive summary (uses both previous outputs)
    summary = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content":
             "Write a 3-sentence executive summary for a C-suite audience. "
             "Lead with the overall sentiment, then the key findings."},
            {"role": "user", "content":
             f"Key points:\n{key_points_raw}\nTone: {sentiment['sentiment']}"},
        ],
        temperature=0.3, max_tokens=300,
    ).choices[0].message.content

    return {
        "key_points": key_points_raw,
        "sentiment": sentiment,
        "executive_summary": summary,
    }


# ── CONTEXT MANAGEMENT ────────────────────────────────────────────────────
# Token counting (use tiktoken for accurate counts with OpenAI-style tokenizers)
# For local models, tiktoken is approximate but close enough for budgeting.
try:
    import tiktoken   # Imported here so the fallback below runs when it isn't installed
    enc = tiktoken.get_encoding("cl100k_base")  # Works for most modern LLMs

    def count_tokens(text: str) -> int:
        return len(enc.encode(text))
except ImportError:
    # Fallback: rough estimate (1 token ≈ 4 chars for English)
    def count_tokens(text: str) -> int:
        return len(text) // 4


def truncate_to_budget(text: str, max_tokens: int) -> str:
    """Truncate text to fit within a token budget. Truncates at word boundary."""
    if count_tokens(text) <= max_tokens:
        return text
    # Binary search for the right truncation point
    words = text.split()
    lo, hi = 0, len(words)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if count_tokens(" ".join(words[:mid])) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1
    return " ".join(words[:lo]) + "... [truncated]"


def compress_conversation_history(
    messages: list[dict],
    max_history_tokens: int = 2000,
    model: str = MODEL,
) -> list[dict]:
    """
    Compress old conversation history when approaching context limits.
    Strategy: summarize old turns, keep recent turns verbatim.
    Keep always: system message, last 4 turns (8 messages)
    Compress: everything in between, but only once the history exceeds
    max_history_tokens
    """
    system = [m for m in messages if m["role"] == "system"]
    non_system = [m for m in messages if m["role"] != "system"]
    history_tokens = sum(count_tokens(m["content"]) for m in non_system)
    if len(non_system) <= 8 or history_tokens <= max_history_tokens:
        return messages  # Nothing to compress
    old_turns = non_system[:-8]     # Compress these
    recent_turns = non_system[-8:]  # Keep these verbatim

    # Summarize old turns
    history_text = "\n".join(
        f"{m['role'].upper()}: {m['content'][:200]}"
        for m in old_turns
    )
    summary = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content":
             "Summarize this conversation history in 3-5 bullet points. "
             "Preserve key decisions, facts, and context needed for future turns."},
            {"role": "user", "content": history_text},
        ],
        temperature=0.0, max_tokens=300,
    ).choices[0].message.content

    # Replace old turns with summary
    summary_message = {
        "role": "user",
        "content": f"[Earlier conversation summary: {summary}]"
    }
    return system + [summary_message] + recent_turns


# ── Context window budgeting guide ────────────────────────────────────────
CONTEXT_BUDGET = """
Typical context allocation for a RAG chat application (128K token model):
- System prompt:     500-1,000 tokens  (keep tight)
- Conversation hist: 2,000-4,000 tokens (compress when larger)
- Retrieved context: 2,000-6,000 tokens (your RAG chunks)
- User message:      100-500 tokens     (the current question)
- Reserved for output: 1,024-2,048 tokens (max_tokens setting)
Total: ~12,000 tokens - well within 128K, leaves room to grow
"""


if __name__ == "__main__":
    import sys

    document = sys.stdin.read() if not sys.stdin.isatty() else (
        "Q3 revenue grew 12% year over year, driven by enterprise subscriptions. "
        "Churn rose slightly in the SMB segment. The new onboarding flow cut "
        "time-to-first-value from 9 days to 3. Support ticket volume fell 18%. "
        "Hiring slowed due to budget constraints."
    )
    print(f"Document tokens: {count_tokens(document)}")
    result = analyze_document_pipeline(truncate_to_budget(document, 6000))
    print(result["executive_summary"])
    print(CONTEXT_BUDGET)
