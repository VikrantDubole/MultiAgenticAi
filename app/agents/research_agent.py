from app.llm.groq import get_llm
from app.state import State
from pydantic import BaseModel, Field
from app.mcp.mcp_research_client import call_research_tool
import os
from dotenv import load_dotenv
import asyncio

load_dotenv()




class ResearchPlan(BaseModel):
    queries: list[str] = Field(
        description="Search queries needed to research the topic."
    )

semaphore = asyncio.Semaphore(3)


async def limited_search(query: str):
    async with semaphore:
        return await call_research_tool(query)


    
async def research_agent(state: State) -> dict:

    topic = state["topic"]
    llm = get_llm()
    research_llm_structured= llm.with_structured_output(ResearchPlan, method="json_mode",)

    response = await research_llm_structured.ainvoke(
        f"""
        You are a research planning agent.
        
        Your job is to determine what information is needed
        to properly research the following topic.
        
        Topic:
        {topic}
        
        Generate focused web search queries.
        
        Rules:
        - Generate 2-4 queries.
        - Queries should cover different aspects of the topic.
        - Prefer queries that can find current and reliable information.
        - Do not write the final answer.

        Return your response as valid JSON using this structure:
        {{
        "queries": [
            "first focused search query",
            "second focused search query"
        ]
        }}

        Return only the JSON object, without Markdown fences.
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