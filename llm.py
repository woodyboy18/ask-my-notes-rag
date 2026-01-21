from langchain_ollama import ChatOllama

def load_ollama_llm(model="llama3"):
    """
    Loads a local Ollama LLaMA 3 model
    """
    return ChatOllama(
        model=model,
        temperature=0
    )
