from langchain_google_genai import ChatGoogleGenerativeAI
import os

def get_gemini_llm():
    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=os.getenv("GEMINI_API_KEY"),
        temperature=0.2
    )