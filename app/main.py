
from app.graph import graph_structure
import asyncio

async def main():
    topic = input("Enter a topic for your LinkedIn post: ").strip()

    if not topic:
        print("Topic cannot be empty.")
        return

    # Initial shared state for LangGraph.
    initial_state = {
        "topic": topic,
        "messages": [],
        "attempt_messages": [],

        "research_findings": [],
        "research_required": True,

        "analysis": {},
        "analysis_required": False,

        "draft": "",
        "reviewer_feedback": "",
        "failed_criteria": [],
        "review_confidence": 0.0,
        "is_approved": False,

        "reflection": "",

        "attempt": 0,
        "max_attempts": 3,

        "next_action": "research",
    }

    print("\nStarting Agentic AI workflow...\n")

    try:
        final_state = await graph_structure.ainvoke(
            initial_state,
            config={"recursion_limit": 50},
        )

        print("\n" + "=" * 50)
        print("WORKFLOW FINISHED")
        print("=" * 50)

        print(f"\nTopic: {final_state.get('topic', '')}")
        print(f"Approved: {final_state.get('is_approved', False)}")
        print(f"Attempts: {final_state.get('attempt', 0)}")

        if final_state.get("is_approved", False):
            print("\nFINAL LINKEDIN POST:\n")
            print(final_state.get("draft", ""))
        else:
            print("\nThe workflow ended without approval.")
            print("Last draft:\n")
            print(final_state.get("draft", ""))
            print("\nLast reviewer feedback:")
            print(final_state.get("reviewer_feedback", ""))

    except Exception as exc:
        print(f"\nWorkflow failed: {exc}")
        raise


if __name__ == "__main__":
        asyncio.run(main())
