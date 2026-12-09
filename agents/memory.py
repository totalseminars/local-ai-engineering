# ── In-context memory (simplest: for single-session conversations) ────────
# agents/memory.py
from collections import deque
from dataclasses import dataclass, field


@dataclass
class ConversationMemory:
    """
    Rolling window of conversation history.
    Keeps the last max_turns turns to prevent context overflow.
    """
    max_turns: int = 20
    _history: deque = field(default_factory=deque)

    def __post_init__(self):
        # One turn = a user message + an assistant reply, so keep 2 * max_turns messages
        self._history = deque(self._history, maxlen=self.max_turns * 2)

    def add_user(self, content: str):
        self._history.append({"role": "user", "content": content})

    def add_assistant(self, content: str):
        self._history.append({"role": "assistant", "content": content})

    def get_messages(self) -> list[dict]:
        return list(self._history)

    def clear(self):
        self._history.clear()


# ── External vector memory (for long conversations / cross-session recall) ──
class VectorMemory:
    """
    Store and retrieve past interactions using Chroma semantic search.
    Good for: long-running agents, agents that need to recall past tasks.
    """

    def __init__(self, embedder, persist_dir: str = "./agent_memory_db"):
        import chromadb
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._col = self._client.get_or_create_collection(
            "agent_memory", metadata={"hnsw:space": "cosine"}
        )
        self._embedder = embedder
        self._counter = self._col.count()

    def store(self, user_msg: str, assistant_msg: str, metadata: dict | None = None):
        turn = f"User: {user_msg}\nAssistant: {assistant_msg}"
        embedding = self._embedder.embed(turn)
        self._counter += 1
        self._col.add(
            ids=[f"turn_{self._counter}"],
            embeddings=[embedding],
            documents=[turn],
            metadatas=[metadata or {}],
        )

    def recall(self, query: str, top_k: int = 3) -> str:
        if self._col.count() == 0:
            return ""
        results = self._col.query(
            query_embeddings=[self._embedder.embed(query)],
            n_results=min(top_k, self._col.count()),
            include=["documents"],
        )
        memories = results["documents"][0]
        if not memories:
            return ""
        return "Relevant past interactions:\n" + "\n---\n".join(memories)
