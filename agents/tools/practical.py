# agents/tools/practical.py
from __future__ import annotations
import subprocess, math, json, re
from pathlib import Path
from agents.tools.base import ToolRegistry

registry = ToolRegistry()


@registry.register
def calculator(expression: str) -> str:
    """
    Evaluate a mathematical expression and return the result.
    Use for any arithmetic, percentage, or mathematical calculation.
    Args:
        expression: A mathematical expression, e.g. "sqrt(144)", "15 * 7 + 3", "2 ** 10"
    """
    # Safe eval: only allow math operations
    allowed = {k: getattr(math, k) for k in dir(math) if not k.startswith("_")}
    allowed.update({"abs": abs, "round": round, "min": min, "max": max, "sum": sum})
    try:
        result = eval(expression, {"__builtins__": {}}, allowed)
        return str(result)
    except ZeroDivisionError:
        return "Error: Division by zero"
    except Exception as e:
        return f"Error evaluating expression '{expression}': {e}"


@registry.register
def read_file(path: str, max_chars: int = 4000) -> str:
    """
    Read the contents of a local file and return them as text.
    Use for reading documents, configuration files, or any local text file.
    Args:
        path: Absolute or relative path to the file
        max_chars: Maximum characters to return (default 4000 to fit in context)
    """
    try:
        content = Path(path).read_text(encoding="utf-8", errors="replace")
        if len(content) > max_chars:
            content = content[:max_chars] + f"\n... [truncated at {max_chars} chars]"
        return content
    except FileNotFoundError:
        return f"Error: File not found: {path}"
    except PermissionError:
        return f"Error: Permission denied: {path}"
    except Exception as e:
        return f"Error reading file: {e}"


@registry.register
def web_search(query: str, max_results: int = 5) -> str:
    """
    Search the web using DuckDuckGo and return a summary of results.
    Use for finding current information, news, documentation, or any web content.
    Requires: pip install duckduckgo-search
    Args:
        query: The search query string
        max_results: Number of results to return (default 5)
    """
    try:
        from duckduckgo_search import DDGS
        results = []
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                results.append(
                    f"Title: {r.get('title', 'N/A')}\n"
                    f"URL: {r.get('href', 'N/A')}\n"
                    f"Summary: {r.get('body', 'N/A')}"
                )
        if not results:
            return f"No results found for: {query}"
        return "\n\n---\n\n".join(results)
    except ImportError:
        return "Error: Install duckduckgo-search: pip install duckduckgo-search"
    except Exception as e:
        return f"Search error: {e}"


@registry.register
def rag_search(query: str, top_k: int = 3) -> str:
    """
    Search the local knowledge base using semantic similarity and return relevant passages.
    Use when the user asks about topics that may be in internal documents, manuals, or policies.
    Args:
        query: The search query: describe what information you need
        top_k: Number of passages to retrieve (default 3)
    """
    try:
        from rag.pipeline import RAGPipeline
        pipeline = RAGPipeline()   # Uses cached instance in production
        retrieved = pipeline.retriever.retrieve(query)
        if not retrieved:
            return "No relevant information found in the knowledge base."
        parts = []
        for i, chunk in enumerate(retrieved[:top_k]):
            source = chunk["metadata"].get("source", "unknown")
            score = chunk.get("score", 0.0)
            parts.append(f"[{i+1}] Source: {source} (score: {score:.2f})\n{chunk['content']}")
        return "\n\n".join(parts)
    except Exception as e:
        return f"Knowledge base search error: {e}"


@registry.register
def run_shell(command: str) -> str:
    """
    Run a shell command and return its output.
    Use for system operations, file listing, process management, git commands.
    WARNING: Only use with safe, read-only commands in production.
    Args:
        command: The shell command to execute (e.g. "ls -la", "git log --oneline -5")
    """
    # Blocklist of dangerous commands: matched against whole shell words, so
    # "rm" blocks "rm -rf /" but not "ls forms/", and "dd" doesn't block "git add".
    BLOCKED = {"rm", "dd", "mkfs", "shutdown", "reboot", "sudo"}
    tokens = re.split(r"[\s;&|]+", command)
    if any(t in BLOCKED or t.startswith("mkfs.") for t in tokens) or "> /dev" in command:
        return f"Error: Command blocked for safety: {command}"
    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=10,        # Never hang the agent loop
        )
        output = result.stdout + result.stderr
        if len(output) > 3000:
            output = output[:3000] + "\n... [truncated]"
        return output or "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: Command timed out after 10 seconds"
    except Exception as e:
        return f"Error running command: {e}"


@registry.register
def get_current_datetime(timezone: str = "UTC") -> str:
    """
    Get the current date and time.
    Use when the task requires knowing the current date or time.
    Args:
        timezone: Timezone name, e.g. "UTC", "US/Eastern", "Europe/London"
    """
    from datetime import datetime, timezone as tz
    import zoneinfo
    try:
        if timezone == "UTC":
            dt = datetime.now(tz.utc)
        else:
            dt = datetime.now(zoneinfo.ZoneInfo(timezone))
        return dt.strftime("%Y-%m-%d %H:%M:%S %Z")
    except Exception:
        return datetime.now(tz.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
