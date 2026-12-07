from langchain_groq import ChatGroq
#from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from app.llm.gemini import get_gemini_llm
import os
load_dotenv()


def get_llm():

    import os

from app.llm.ollama import get_ollama_llm

def get_llm():
    provider = os.getenv("LLM_PROVIDER", "groq").lower()

    if provider == "gemini":
        return get_gemini_llm()

    if provider == "ollama":
        return get_ollama_llm()

    elif provider == "groq":
        return ChatGroq(model="openai/gpt-oss-20b",temperature=0.2)

    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")

    #if LLM_PROVIDER == os.getenv("LLM_PROVIDER", "gemini").lower()

    llm = ChatGroq(model="openai/gpt-oss-120b",temperature=0.2)

    return llm

def get_llm2():
    llm2 = ChatGroq(model="openai/gpt-oss-20b",temperature=0.2)

    return llm2

# def get_llm3():
#     return ChatGoogleGenerativeAI(
#         model="gemini-2.5-flash",
#         google_api_key=os.getenv("GEMINI_API_KEY"),
#         temperature=0.2)