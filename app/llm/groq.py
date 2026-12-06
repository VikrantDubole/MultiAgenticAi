from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()


def get_llm():
    llm = ChatGroq(model="openai/gpt-oss-120b",temperature=0.2)

    return llm

def get_llm2():
    llm2 = ChatGroq(model="openai/gpt-oss-20b",temperature=0.2)

    return llm2