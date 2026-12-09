# agents/executor.py
from __future__ import annotations
import json, logging, re, traceback
import asyncio, concurrent.futures
from agents.tools.base import ToolRegistry

logger = logging.getLogger(__name__)


def _run_coroutine(coro):
    """
    Run an async tool to completion from synchronous code.
    Inside an already-running event loop (e.g. an async FastAPI route),
    asyncio.run() would fail, so the coroutine runs on a worker thread
    with its own loop instead.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)          # No loop running: plain asyncio.run
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


class ToolExecutor:
    """
    Executes tool calls from the LLM: both native function calling format
    and text-based ReAct format.
    Always returns a string result (never raises to the agent loop).
    """

    def __init__(self, registry: ToolRegistry):
        self.registry = registry

    def execute(self, tool_name: str, args: dict) -> str:
        """Execute a tool by name with arguments. Returns string result."""
        tool = self.registry.get(tool_name)
        if tool is None:
            available = ", ".join(t.name for t in self.registry.list_tools())
            return (
                f"Error: Tool '{tool_name}' not found. "
                f"Available tools: {available}"
            )
        logger.info("Executing tool: %s(%s)", tool_name, json.dumps(args)[:200])
        try:
            if tool.is_async:
                result = _run_coroutine(tool.function(**args))
            else:
                result = tool.function(**args)
            # Always return a string
            result_str = str(result) if not isinstance(result, str) else result
            logger.info("Tool result: %s", result_str[:200])
            return result_str
        except TypeError as e:
            return f"Error: Invalid arguments for tool '{tool_name}': {e}"
        except Exception as e:
            logger.error("Tool '%s' raised an exception: %s", tool_name, e)
            return f"Error executing '{tool_name}': {type(e).__name__}: {e}"

    def execute_openai_tool_call(self, tool_call) -> str:
        """Execute a tool call from OpenAI native function calling response."""
        try:
            args = json.loads(tool_call.function.arguments)
        except json.JSONDecodeError as e:
            return f"Error: Could not parse tool arguments as JSON: {e}"
        return self.execute(tool_call.function.name, args)

    def execute_react_text(self, action_text: str) -> str:
        """
        Execute a tool call from ReAct-format text.
        Expected format: tool_name({"key": "value"})
        """
        match = re.match(r"\s*(\w+)\s*\((.*)\)\s*$", action_text.strip(), re.DOTALL)
        if not match:
            return f"Error: Could not parse action: '{action_text}'. Expected: tool_name({{...}})"
        tool_name = match.group(1)
        args_str = match.group(2).strip()
        try:
            args = json.loads(args_str) if args_str else {}
        except json.JSONDecodeError:
            # Try to be forgiving: wrap in braces if looks like key:value
            try:
                args = json.loads("{" + args_str + "}")
            except json.JSONDecodeError:
                return f"Error: Invalid JSON arguments: {args_str}"
        return self.execute(tool_name, args)
