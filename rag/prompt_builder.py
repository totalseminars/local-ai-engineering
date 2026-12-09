# rag/prompt_builder.py
from __future__ import annotations
from dataclasses import dataclass


@dataclass
class RAGPrompt:
    """A fully-constructed RAG prompt ready to send to the LLM."""
    system: str
    context_block: str
    user_message: str
    sources: list[str]

    def to_messages(self) -> list[dict]:
        """Convert to the messages format expected by the LLM API."""
        return [
            {"role": "system", "content": self.system},
            {"role": "user", "content": f"{self.context_block}\n\n{self.user_message}"},
        ]


class PromptBuilder:
    """Build RAG prompts from retrieved chunks and user queries."""

    # ── Template 1: Standard RAG (concise, general purpose) ───────────────
    STANDARD_SYSTEM = """You are a helpful AI assistant with access to a knowledge base.
Answer the user's question based ONLY on the provided context.
If the answer is not in the context, say "I don't have information about that in my knowledge base."
Do not make up information or use knowledge outside the provided context.
Be concise and direct."""

    # ── Template 2: Citation-aware (enterprise, auditable) ────────────────
    CITATION_SYSTEM = """You are a helpful AI assistant with access to a knowledge base.
Answer the user's question based ONLY on the provided context documents.
Rules:
1. Base your answer solely on the context provided.
2. After each key claim, cite the source in brackets, e.g. [Source: document.pdf, p.3]
3. If the answer is not in the context, respond: "I don't have information about that in my knowledge base."
4. Never invent information not present in the context.
5. If context is contradictory, note the contradiction and present both views."""

    def build(
        self,
        query: str,
        retrieved_chunks: list[dict],
        template: str = "standard",
        max_context_chars: int = 6000,
    ) -> RAGPrompt:
        """
        Build a RAG prompt from a query and retrieved chunks.
        max_context_chars limits total context to avoid overflowing the context window.
        Rule of thumb: 6000 chars ≈ 1500 tokens. For a 128K context model,
        you could use much more, but keeping context focused improves quality.
        """
        if not retrieved_chunks:
            context_block = "No relevant documents found in the knowledge base."
            sources = []
        else:
            context_block, sources = self._build_context(
                retrieved_chunks, max_context_chars
            )

        system = (
            self.CITATION_SYSTEM if template == "citation"
            else self.STANDARD_SYSTEM
        )

        return RAGPrompt(
            system=system,
            context_block=context_block,
            user_message=query,
            sources=sources,
        )

    def _build_context(
        self,
        chunks: list[dict],
        max_chars: int,
    ) -> tuple[str, list[str]]:
        """Format retrieved chunks into a context block with source labels."""
        sections = []
        sources = []
        total_chars = 0

        for i, chunk in enumerate(chunks):
            source = chunk["metadata"].get("source", f"Document {i+1}")
            page = chunk["metadata"].get("page", "")
            score = chunk.get("score", 0.0)

            # Source label: shown to LLM for citation
            label = f"[{i+1}] Source: {source}"
            if page:
                label += f", page {page}"
            section = f"{label}\n{chunk['content']}"

            # Respect context limit: truncate if needed
            if total_chars + len(section) > max_chars:
                remaining = max_chars - total_chars
                if remaining < 100:
                    break   # Too little space to add meaningfully
                section = section[:remaining] + "... [truncated]"

            sections.append(section)
            sources.append(source)
            total_chars += len(section)

        context_block = (
            "--- CONTEXT DOCUMENTS ---\n"
            + "\n\n".join(sections)
            + "\n--- END CONTEXT ---"
        )
        return context_block, sources
