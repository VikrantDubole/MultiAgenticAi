
from app.graph import graph_structure


async def multiagenticai_node(state: dict) -> dict:
    question = state["question"]

    # External research is needed for "multiagenticai" and "both".
    research_required = state.get("route") in (
        "multiagenticai",
        "both"
    )

    workflow_state = {
        "question": question,
        "topic": question,
        "transcript_evidence": state.get("transcript_evidence", []),
        "research_findings": state.get("research_findings", []),
        "research_required": research_required,
        "analysis_required": True,
        "analysis": {},
        "draft": "",
        "reviewer_feedback": "",
        "review_confidence": 0.0,
        "failed_criteria": [],
        "next_action": "research" if research_required else "analyst",
        "is_approved": False,
        "attempt": 0,
        "max_attempts": 3,
        "reflection": "",
        "attempt_messages": [],
        "messages": []
    }

    result = await graph_structure.ainvoke(workflow_state)

    is_approved = result.get("is_approved", False)

    if is_approved:
        final_answer = result.get("draft", "")
    else:
        final_answer = (
            "I couldn't produce an answer that passed the evidence "
            "and quality review after the allowed attempts. "
            "Please refine the question or provide additional evidence."
        )

    return {
        "final_answer": final_answer,
        "research_findings": result.get("research_findings", []),
    }
