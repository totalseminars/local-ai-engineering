# prompts/01_anatomy.py
# Episode 9.02 — Prompt Anatomy: System, User, Assistant
from openai import OpenAI

client = OpenAI(base_url="http://localhost:11434/v1", api_key="local")

# ── The three roles ────────────────────────────────────────────────────────
# SYSTEM: persistent instructions that govern the entire conversation.
# The model treats this as authoritative background context.
# Put here: persona, constraints, output format rules, domain context,
#           safety instructions, tool descriptions.
# Don't put here: the actual task or question (that's the user role).
# Note: some models weigh system instructions less than others.
#       Llama 3.1 and Qwen 2.5 are strong system prompt followers.

# USER: the human's input at each turn.
# The model treats this as the request to respond to.
# Put here: the actual question or task, examples (in few-shot), input data.
# Don't put here: instructions you want to persist across turns
#                 (they'll be forgotten - use system for that).

# ASSISTANT: the model's previous responses.
# When you include past assistant messages, you're giving the model
# its own conversation history. This is how multi-turn memory works.
# You can also "pre-fill" the assistant role to steer output format:
#   {"role": "assistant", "content": "```json\n"}
# This primes the model to continue in JSON format.

messages = [
    {
        "role": "system",
        "content": """You are a technical documentation assistant for a software company.
Your responsibilities:
- Answer questions about the codebase accurately and concisely
- If you don't know something, say so: never guess
- Format code examples in markdown code blocks
- Keep responses under 300 words unless more detail is explicitly requested
- Always mention relevant file paths when discussing code""",
    },
    {
        "role": "user",
        "content": "How does the authentication middleware work?",
    },
    # In a multi-turn conversation, previous assistant messages go here:
    # {"role": "assistant", "content": "The auth middleware is in src/app/middleware/auth.py..."},
    # {"role": "user", "content": "How do I add a new API key?"},
]

# ── COMMON MISTAKES ────────────────────────────────────────────────────────
# ❌ Mistake 1: No system prompt - relying on the model's defaults
messages_bad = [{"role": "user", "content": "Summarize this document in bullet points: ..."}]
# Model may use any format, any length, any tone.

# ✅ Fix: Explicit system prompt with format, length, and tone instructions
messages_good = [
    {"role": "system", "content": "You are a document summarizer. Always respond with exactly 5 bullet points. Be concise. Use present tense."},
    {"role": "user", "content": "Summarize this document: ..."},
]

# ❌ Mistake 2: Putting task-specific instructions in system when they should be in user
# System prompts should contain PERSISTENT rules. Task-specific context belongs in user.

# ❌ Mistake 3: Mixing system and user content: "Here are your instructions: [system stuff]. Now answer: [question]"
# Keep them in separate roles. The model is trained to treat them differently.

# ✅ Pre-filling assistant response to force a format:
messages_prefill = [
    {"role": "system", "content": "Return only valid JSON."},
    {"role": "user", "content": "Extract: name, age from 'John is 32 years old'"},
    {"role": "assistant", "content": '{"'},  # Prime the model to start JSON
]

# Key rule: system = WHAT the model is
#           user   = WHAT the model should do RIGHT NOW
# Critical: put important instructions EARLY - weighted more heavily


if __name__ == "__main__":
    response = client.chat.completions.create(
        model="llama3.1:8b",
        messages=messages,
        temperature=0.3,
        max_tokens=512,
    )
    print(response.choices[0].message.content)
