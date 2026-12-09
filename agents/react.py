# agents/react.py
# Episode 8.02 — The ReAct Pattern: system prompt + output parser.
#
# The ReAct loop in pseudocode:
#
# 1. User sends task: "What is the square root of the number of days in a leap year?"
#
# 2. LLM produces:
#    Thought: I need to find the number of days in a leap year, then compute the square root.
#    Action: calculator({"expression": "366"})
#
# 3. Tool executor runs calculator("366") -> "366"
#    (In this case we already know, but the LLM could have searched first)
#
# 4. Add to context:
#    Observation: 366
#
# 5. LLM produces:
#    Thought: Now I need to compute sqrt(366).
#    Action: calculator({"expression": "sqrt(366)"})
#
# 6. Observation: 19.131126...
#
# 7. LLM produces:
#    Thought: I have the answer.
#    Final Answer: The square root of the number of days in a leap year (366) is approximately 19.13.
#
# Loop ends. Return final answer.

# ── ReAct system prompt ────────────────────────────────────────────────────
REACT_SYSTEM_PROMPT = """You are a helpful AI assistant with access to tools.
Use the following format EXACTLY for every response:
Thought: [Reason step by step about what you need to do]
Action: [tool_name({{"param": "value"}})]
OR, when you have enough information to answer:
Thought: [I now have everything I need to answer]
Final Answer: [Your complete answer to the user's question]
Rules:
1. Always start with Thought:
2. After a Thought, output EITHER Action: OR Final Answer: - never both.
3. Actions must be valid JSON: tool_name({{"key": "value"}})
4. Wait for the Observation before producing the next Thought.
5. Use tools when you need information you don't have. Don't guess.
6. If a tool returns an error, try a different approach or tool.
7. Stop and give a Final Answer when you have what you need.
Available tools:
{tool_descriptions}
Begin!"""

# ── Parsing ReAct output ───────────────────────────────────────────────────
import re, json


def parse_react_output(llm_output: str) -> dict:
    """
    Parse LLM output into structured thought/action/final_answer.
    Returns: {"type": "action", "tool": "name", "args": {...}, "thought": "..."}
    or: {"type": "final_answer", "content": "...", "thought": "..."}
    """
    # Extract thought
    thought_match = re.search(r"Thought:\s*(.+?)(?=Action:|Final Answer:|$)", llm_output, re.DOTALL)
    thought = thought_match.group(1).strip() if thought_match else ""

    # Check for final answer
    final_match = re.search(r"Final Answer:\s*(.+)", llm_output, re.DOTALL)
    if final_match:
        return {"type": "final_answer", "content": final_match.group(1).strip(), "thought": thought}

    # Check for action: tool_name({...}), with or without the surrounding parentheses/brackets
    action_match = re.search(r"Action:\s*\[?\s*(\w+)\s*\(?\s*(\{.*\})\s*\)?", llm_output, re.DOTALL)
    if action_match:
        tool_name = action_match.group(1)
        try:
            args = json.loads(action_match.group(2))
        except json.JSONDecodeError:
            args = {}
        return {"type": "action", "tool": tool_name, "args": args, "thought": thought}

    # Couldn't parse: treat as final answer to avoid infinite loop
    return {"type": "final_answer", "content": llm_output.strip(), "thought": thought}
