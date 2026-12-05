from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from app.schemas.research_response import ResearchResult


MCP_SERVER_URL = "http://127.0.0.1:8000/mcp"


async def call_research_tool(query: str):
    async with streamable_http_client(MCP_SERVER_URL) as (
        read_stream,
        write_stream,
        _
    ):
        async with ClientSession(read_stream, write_stream) as session:

            await session.initialize()

            result = await session.call_tool(
                "web_search",
                {"query": query}
            )

            if result.isError:
                raise RuntimeError(
                    f"Research MCP tool failed: {result.content}"
                )
            
            structured_data = result.structuredContent #convert to json

            return ResearchResult.model_validate(  #model_validate is in BaseModel
                structured_data
            )