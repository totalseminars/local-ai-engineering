# agents/tool_calling_demo.py
# Episode 8.03 — Native tool / function calling with the OpenAI-compatible API
from openai import OpenAI
import json

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

# ── Define a tool in JSON Schema format ───────────────────────────────────
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "The city name, e.g. 'London'"
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "Temperature unit"
                    }
                },
                "required": ["city"]
            }
        }
    }
]


def get_weather(city: str, unit: str = "celsius") -> dict:
    """Stand-in for a real weather API call (keeps the demo offline)."""
    temp_c = {"tokyo": 22, "london": 14, "denver": 18}.get(city.lower(), 20)
    temp = temp_c if unit == "celsius" else round(temp_c * 9 / 5 + 32)
    return {"city": city, "temperature": temp, "unit": unit, "conditions": "partly cloudy"}


def execute_tool(name: str, args: dict):
    """Dispatch a tool call by name. Returns a string-able result."""
    registry = {"get_weather": get_weather}
    if name not in registry:
        return f"Error: unknown tool '{name}'"
    try:
        return registry[name](**args)
    except Exception as e:
        return f"Error executing {name}: {e}"


def main():
    # ── Make a tool-calling request ────────────────────────────────────────
    response = client.chat.completions.create(
        model="llama3.1:8b",       # Must support function calling
        messages=[
            {"role": "user", "content": "What's the weather in Tokyo?"}
        ],
        tools=tools,
        tool_choice="auto",        # Let the LLM decide when to use tools
    )
    message = response.choices[0].message

    # ── Handle the response ────────────────────────────────────────────────
    if message.tool_calls:
        # LLM wants to call a tool
        for tool_call in message.tool_calls:
            print(f"Tool: {tool_call.function.name}")
            print(f"Args: {tool_call.function.arguments}")  # JSON string
            args = json.loads(tool_call.function.arguments)
            # -> {"city": "Tokyo", "unit": "celsius"}

            # Execute the tool
            result = execute_tool(tool_call.function.name, args)

            # Feed the result back to the LLM
            followup = client.chat.completions.create(
                model="llama3.1:8b",
                messages=[
                    {"role": "user", "content": "What's the weather in Tokyo?"},
                    message,           # The LLM's tool call message
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(result),
                    }
                ],
                tools=tools,
            )
            print(followup.choices[0].message.content)
    else:
        # LLM answered directly without needing a tool
        print(message.content)


# ── tool_choice options ────────────────────────────────────────────────────
# "auto"    : LLM decides whether to use a tool or answer directly (default)
# "none"    : Force the LLM to answer without tools
# "required": Force the LLM to call a tool (any tool)
# {"type": "function", "function": {"name": "my_tool"}}: Force a specific tool

if __name__ == "__main__":
    main()
