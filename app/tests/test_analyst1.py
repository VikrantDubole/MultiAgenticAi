import asyncio

from app.agents.analyst_agent import analyst


async def main():

    state = {
        "topic": "agentic AI",
        "research_findings": [
            {
                "query": "latest trends in agentic AI",
                "summary": "Agentic AI systems are increasingly being used for multi-step tasks.",
                "sources": [
                    {
                        "title": "Example Source",
                        "url": "https://example.com",
                        "snippet": "Agentic AI systems are becoming more capable."
                    }
                ]
            },
            {
                "query": "enterprise adoption of agentic AI",
                "summary": "Organizations are exploring agentic AI for workflow automation.",
                "sources": [
                    {
                        "title": "Example Enterprise Source",
                        "url": "https://example.com",
                        "snippet": "Companies are experimenting with AI agents."
                    }
                ]
            }
        ]
    }

    result = await analyst(state)

    print("\nANALYSIS\n")

    print(result["analysis"])


if __name__ == "__main__":
    asyncio.run(main())