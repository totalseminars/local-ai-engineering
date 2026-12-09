# prompts/02_shot_patterns.py
# Episode 9.03 — Zero-shot, Few-shot & Chain-of-Thought
from openai import OpenAI

client = OpenAI(base_url="http://localhost:11434/v1", api_key="local")
MODEL = "llama3.1:8b"


def complete(system: str, user: str, temp: float = 0.3) -> str:
    r = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
        temperature=temp, max_tokens=1024,
    )
    return r.choices[0].message.content


# ── ZERO-SHOT ─────────────────────────────────────────────────────────────
# Works when: task is common, format is flexible, model has seen similar tasks
# Fails when: specific output format required, task is novel or ambiguous
ZERO_SHOT_SYSTEM = "You are a helpful assistant."
ZERO_SHOT_USER = (
    "Classify this support ticket as 'billing', 'technical', or 'account': "
    "'My invoice shows a charge I don't recognize from last month.'"
)
# → billing  (correct, but may vary in format: "billing", "Billing", "This is a billing issue")

# ── FEW-SHOT ──────────────────────────────────────────────────────────────
# Works when: specific output format needed, task is novel, consistency matters
# Key: examples must be high quality, representative, and varied
few_shot_system = """Classify support tickets. Reply with ONLY one word: billing, technical, or account.
Examples:
Ticket: "My password reset email never arrived." → account
Ticket: "The API is returning 500 errors on /v1/chat" → technical
Ticket: "I was charged twice this month" → billing
Ticket: "I can't log in with Google SSO" → account
Ticket: "The dashboard won't load in Firefox" → technical"""
FEW_SHOT_USER = "Ticket: 'My invoice shows a charge I don't recognize from last month.'"
# → billing  (now consistent: always one word)

# ── CHAIN-OF-THOUGHT ──────────────────────────────────────────────────────
# Works when: multi-step reasoning, math, logic, complex analysis
# The model "thinks out loud" which forces more careful reasoning
cot_system = """You are a careful analyst. Before giving your answer,
work through the problem step by step. Show your reasoning.
Format:
Reasoning: [step by step analysis]
Answer: [your final conclusion]"""
COT_USER = """A company has 3 servers. Each server can handle 500 requests/second.
They expect 1,200 requests/second at peak. They want 40% headroom above peak.
Do they have enough capacity? How many servers would they need to be safe?"""
# Reasoning: 3 servers × 500 = 1,500 req/s capacity.
#            Peak demand: 1,200 req/s. With 40% headroom: 1,200 × 1.4 = 1,680 req/s needed.
#            1,500 < 1,680, so current capacity is insufficient.
#            Servers needed: ceil(1,680 / 500) = 4 servers.
# Answer: No, they need 4 servers.

# ── FEW-SHOT + CHAIN-OF-THOUGHT (hybrid) ──────────────────────────────────
# Most powerful for complex, format-sensitive reasoning tasks
hybrid_system = """Analyze the sentiment of customer feedback. Think step by step.
Example:
Feedback: "The product arrived fast but the packaging was damaged."
Reasoning: Two aspects mentioned. Speed is positive. Packaging damage is negative.
The negative is about product handling not product quality.
Overall tone is mixed but the core product wasn't criticized.
Sentiment: mixed
Key issues: packaging_damage
Positive aspects: delivery_speed
Now analyze the following feedback in exactly the same format."""
HYBRID_USER = 'Feedback: "Setup took 3 hours and the docs are confusing, but once running it\'s incredibly fast."'

# ── WHEN TO USE WHICH ─────────────────────────────────────────────────────
# Zero-shot:  simple tasks, flexible format, model clearly knows the domain
# Few-shot:   specific format required, novel task, consistency is critical
# CoT:        multi-step reasoning, math, logic, complex analysis
# Hybrid:     all of the above - complex + specific format + reasoning required


if __name__ == "__main__":
    zero_shot = complete(
        system=ZERO_SHOT_SYSTEM,
        user=ZERO_SHOT_USER,
    )
    print("ZERO-SHOT:", zero_shot)

    few_shot = complete(
        system=few_shot_system,
        user=FEW_SHOT_USER,
    )
    print("FEW-SHOT:", few_shot)

    cot = complete(
        system=cot_system,
        user=COT_USER,
    )
    print("CHAIN-OF-THOUGHT:", cot)

    hybrid = complete(
        system=hybrid_system,
        user=HYBRID_USER,
    )
    print("HYBRID:", hybrid)
