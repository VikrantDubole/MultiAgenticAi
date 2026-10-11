
from pprint import pprint

from app.graph import graph_structure


def test_graph_smoke():
    initial_state = {
        "topic": (
            "Lessons software engineers can learn from building "
            "reliable AI agents"
        ),
        "messages": [],
        "attempt_messages": [],
        "research_findings": [],
        "research_required": False,
        "analysis": {},
        "analysis_required": False,
        "draft": "",
        "reviewer_feedback": "",
        "next_action": "writer",
        "is_approved": False,
        "attempt": 0,
        "max_attempts": 2,
        "reflection": "",
        "failed_criteria": [],
        "review_confidence": 0.0,
    }

    print("\nStarting REAL LangGraph workflow...")
    print(f"Topic: {initial_state['topic']}")
    print(f"Maximum writing attempts: {initial_state['max_attempts']}")

    try:
        result = graph_structure.invoke(
            initial_state,
            config={
                "recursion_limit": 25,
            },
        )

        print("\n" + "=" * 60)
        print("WORKFLOW FINISHED")
        print("=" * 60)

        print("\nFinal draft:")
        print(result.get("draft", "(No draft generated)"))

        print("\nApproval status:")
        print(result.get("is_approved"))

        print("\nWriting attempts:")
        print(result.get("attempt"))

        print("\nReviewer feedback:")
        print(result.get("reviewer_feedback"))

        print("\nFailed criteria:")
        pprint(result.get("failed_criteria", []))

        print("\nReflection:")
        print(result.get("reflection", ""))

        print("\nNext action:")
        print(result.get("next_action"))

        if result.get("draft"):
            print("\nSMOKE TEST PASSED: A draft was generated.")
        else:
            print(
                "\nSMOKE TEST INCOMPLETE: "
                "The workflow finished without a draft."
            )

        if not result.get("is_approved", False):
            print(
                "Note: The draft was not approved within the workflow. "
                "Inspect the feedback and attempt count."
            )

    except Exception as exc:
        print("\nSMOKE TEST FAILED")
        print(f"Error type: {type(exc).__name__}")
        print(f"Error details: {exc}")
        raise


if __name__ == "__main__":
    test_graph_smoke()
