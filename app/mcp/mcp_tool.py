
from langchain_mcp_adapters.client import MultiServerMCPClient


async def load_mcp_tools():
    """Discover tools exposed by our local MCP server."""

    client = MultiServerMCPClient(
        {
            "tavily": {
                "url": "http://127.0.0.1:8000/mcp",
                "transport": "streamable_http",
            }
        }
    )

    tools = await client.get_tools()

    if not tools:
        raise RuntimeError(
            "No MCP tools were discovered. "
            "Check whether the MCP server is running."
        )

    print("\nDiscovered MCP tools:")
    for tool in tools:
        print(f"- {tool.name}: {tool.description}")

    return client, tools
