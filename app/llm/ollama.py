from langchain_ollama import ChatOllama


def get_ollama_llm():
    return ChatOllama(
        model="qwen2.5:3b",
        base_url="http://localhost:11434",
        temperature=0.2,
        num_predict=512
    )