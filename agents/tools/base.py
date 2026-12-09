# agents/tools/base.py
from __future__ import annotations
import inspect, json
from typing import Callable, Any, get_type_hints
from dataclasses import dataclass


@dataclass
class ToolDefinition:
    """A registered tool with its schema and Python function."""
    name: str
    description: str
    parameters: dict          # JSON Schema
    function: Callable
    is_async: bool = False

    def to_openai_schema(self) -> dict:
        """Convert to the format expected by the OpenAI tools parameter."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            }
        }

    def to_text_description(self) -> str:
        """Human-readable description for text-based ReAct prompting."""
        params = ", ".join(
            f"{k}: {v.get('type', 'any')}"
            for k, v in self.parameters.get("properties", {}).items()
        )
        return f"{self.name}({params}): {self.description}"


class ToolRegistry:
    """Central registry for agent tools. Auto-generates JSON Schema from type hints."""

    # Python type -> JSON Schema type mapping
    TYPE_MAP = {
        "str": "string", "int": "integer", "float": "number",
        "bool": "boolean", "list": "array", "dict": "object",
    }

    def __init__(self):
        self._tools: dict[str, ToolDefinition] = {}

    def register(self, func: Callable) -> Callable:
        """
        Decorator: register a function as a tool.
        Extracts name, description, and parameter schema from the function.
        Usage:
            @registry.register
            def calculator(expression: str) -> str:
                '''Evaluate a mathematical expression. Returns the result as a string.'''
                ...
        """
        name = func.__name__
        doc = inspect.getdoc(func) or f"Call {name}"
        description = doc.split("\n")[0].strip()   # First line of docstring

        # Build JSON Schema from type hints
        hints = get_type_hints(func)
        sig = inspect.signature(func)
        required = []
        properties = {}

        # Parse parameter docstring for descriptions
        param_docs = self._parse_param_docs(doc)

        for param_name, param in sig.parameters.items():
            if param_name == "return":
                continue
            type_name = hints.get(param_name, str).__name__
            json_type = self.TYPE_MAP.get(type_name, "string")
            prop = {"type": json_type}
            if param_name in param_docs:
                prop["description"] = param_docs[param_name]
            # Add enum if there's a Literal annotation
            properties[param_name] = prop
            if param.default is inspect.Parameter.empty:
                required.append(param_name)

        schema = {
            "type": "object",
            "properties": properties,
            "required": required,
        }

        self._tools[name] = ToolDefinition(
            name=name,
            description=description,
            parameters=schema,
            function=func,
            is_async=inspect.iscoroutinefunction(func),
        )
        return func

    def get(self, name: str) -> ToolDefinition | None:
        return self._tools.get(name)

    def list_tools(self) -> list[ToolDefinition]:
        return list(self._tools.values())

    def to_openai_schemas(self) -> list[dict]:
        return [t.to_openai_schema() for t in self._tools.values()]

    def to_text_descriptions(self) -> str:
        return "\n".join(t.to_text_description() for t in self._tools.values())

    def _parse_param_docs(self, docstring: str) -> dict[str, str]:
        """Extract param descriptions from numpy/Google-style docstrings."""
        param_docs = {}
        in_args = False
        for line in docstring.split("\n"):
            stripped = line.strip()
            if stripped in ("Args:", "Parameters:"):
                in_args = True
                continue
            if in_args and stripped and not stripped.startswith(" ") and stripped.endswith(":"):
                in_args = False
            if in_args and ":" in stripped:
                param, _, desc = stripped.partition(":")
                param_docs[param.strip()] = desc.strip()
        return param_docs
