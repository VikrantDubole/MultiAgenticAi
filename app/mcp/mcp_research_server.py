"""This server is needed when we want to add more tools froms different provider liks github, or else our client can connet directly"""


from langchain_mcp_adapters.client import MultiServerMCPClient
from mcp.server.fastmcp import FastMCP
from app.schemas.research_response import ResearchResult, ResearchSource
from tavily import TavilyClient
import os
from dotenv import load_dotenv

load_dotenv()

mcp = FastMCP("ResearchServer")
# mcp = FastMCP("ResearchServer")

# client = MultiServerMCPClient(
    
# )

tavily_client = TavilyClient(
    api_key=os.getenv("TAVILY_API_KEY")
)
@mcp.tool()
def web_search(query: str) -> ResearchResult:
   """
    Search the web for information related to a query.

    Args:
        query: The topic or question to research.

    Returns:
        Search results relevant to the query.
   """
   
   response = tavily_client.search(
       query=query,
       search_depth="basic",
       max_results=4,
       include_answer=True
   )
   sources =[]
    #converting to pydantic format ie our object  type

   for result in response.get("results",[]):
       sources.append(
           ResearchSource(
               title=result.get("title",""),
               url=result.get("url",""),
               snippet=result.get("content",""),

           )
       )
       
   return ResearchResult(
       query=query,
       summary=response.get("answer",""),
       sources=sources,
   )


if __name__ == "__main__":
    mcp.run(transport="streamable-http")