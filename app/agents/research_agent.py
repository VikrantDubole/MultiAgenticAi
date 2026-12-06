from app.llm.groq import get_llm
from app.state import State
from pydantic import BaseModel, Field, AliasChoices
from app.mcp.mcp_research_client import call_research_tool
import os
from dotenv import load_dotenv
import asyncio

load_dotenv()




class ResearchPlan(BaseModel):
    queries: list[str] = Field(
        validation_alias=AliasChoices("queries", "search_queries"),
        description="Search queries needed to research the topic."
    )

semaphore = asyncio.Semaphore(3)


async def limited_search(query: str):
    async with semaphore:
        return await call_research_tool(query)


    
async def research_agent(state: State) -> dict:

    
    question = state.get("question") or state.get("topic", "")
    llm = get_llm()
    research_llm_structured = llm.with_structured_output(
        ResearchPlan,
        method="json_mode"
    )

    response = await research_llm_structured.ainvoke(
        f"""
You are the external research agent in an Agentic RAG system.

Your task is to identify external information needed to answer
the user's question.

USER QUESTION:
{question}

Generate 2-4 focused web search queries.
You must return your response in valid JSON format.
Requirements:
- Focus on facts that help answer the question.
- Prefer authoritative and reliable sources.
- Search for current information when the question requires it.
- Avoid duplicate or overly broad queries.
- Do not answer the question yourself.

Return valid JSON with a field named "queries"
containing a list of search query strings.

"""
    )

    #research_results =[]
    
    #Sequential, making it parallel so it will not wait for tavily response and sends other query
    # for query in response.queries:
    #     result = await call_research_tool(query)
    #     research_results.append(result.model_dump())


    research_results = await asyncio.gather(
        *[
            limited_search(query)
            for query in response.queries
        ]
    )

    return {
        "research_findings": research_results,
        "research_required":False
    }