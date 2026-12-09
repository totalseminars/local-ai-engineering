# ── Full OpenAI compatibility demo (Episode 6.06) ──────────────────────────
# Any of these clients work against our service with just base_url changed:

if __name__ == "__main__":
    # 1. openai Python SDK
    from openai import OpenAI
    client = OpenAI(base_url="http://localhost:8000/v1", api_key="your-key")
    models = client.models.list()
    print([m.id for m in models.data])

    # 2. LangChain (pip install langchain-openai)
    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(
        base_url="http://localhost:8000/v1",
        api_key="your-key",
        model="llama3.1:8b",
    )
    result = llm.invoke("What is quantization?")

    # 3. LlamaIndex (pip install llama-index-llms-openai-like)
    from llama_index.llms.openai_like import OpenAILike
    llm = OpenAILike(
        api_base="http://localhost:8000/v1",
        api_key="your-key",
        model="llama3.1:8b",
        is_chat_model=True,
    )

    # 4. Direct curl
    # curl http://localhost:8000/v1/chat/completions \
    #   -H "Authorization: Bearer your-key" \
    #   -H "Content-Type: application/json" \
    #   -d '{"model":"llama3.1:8b","messages":[{"role":"user","content":"Hello"}]}'
