"""
local_ai_client - A production-ready Python client for local LLMs (Chapter 5).

Usage:
    from local_ai_client import LocalAIClient
    client = LocalAIClient(base_url="http://localhost:11434/v1", model="llama3.1:8b")
    response = client.complete("What is quantization?")
"""
from .client import LocalAIClient

__all__ = ["LocalAIClient"]
