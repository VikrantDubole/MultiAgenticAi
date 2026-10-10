# import asyncio
# from app.mcp.mcp_research_client import call_research_tool


# async def main():

#     result = await call_research_tool(
#         "latest developments in agentic AI"
#     )

#     print("\nQUERY:")
#     print(result.query)

#     print("\nSUMMARY:")
#     print(result.summary)

#     print("\nSOURCES:")

#     for source in result.sources:
#         print(f"\nTitle: {source.title}")
#         print(f"URL: {source.url}")
#         print(f"Snippet: {source.snippet}")


# if __name__ == "__main__":
#     asyncio.run(main())

import asyncio

from app.agents.research_agent import research_agent


async def main():

    state = {
        "topic": "latest trends in agentic AI",
        "research_findings": [],
        "research_required": True,
    }

    result = await research_agent(state)

    print("\nRESEARCH FINDINGS\n")

    for finding in result["research_findings"]:

        print("\nQUERY:")
        print(finding["query"])

        print("\nSUMMARY:")
        print(finding["summary"])

        print("\nSOURCES:")

        for source in finding["sources"]:
            print(f"- {source['title']}")
            print(f"  {source['url']}")


if __name__ == "__main__":
    asyncio.run(main())