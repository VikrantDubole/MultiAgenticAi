
from unittest.mock import Mock

from langgraph.graph import StateGraph, START, END

from app.state import State
from app.agents.supervisor_agent import route_from_supervisor
from app.agents.reviewer_agent import route_after_review


def make_state(**overrides):
    state = {
        "topic": "How generative AI improves software development",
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
        "max_attempts": 3,
        "reflection": "",
        "failed_criteria": [],
        "review_confidence": 0.0,
    }
    state.update(overrides)
    return state


def build_e2e_graph(
    supervisor,
    writer,
    reviewer,
    reflection,
    research=None,
    analyst=None,
):
    graph = StateGraph(State)

    graph.add_node("supervisor", supervisor)
    graph.add_node("writer", writer)
    graph.add_node("reviewer", reviewer)
    graph.add_node("reflection", reflection)
    graph.add_node("research", research or Mock())
    graph.add_node("analyst", analyst or Mock())

    graph.add_edge(START, "supervisor")

    graph.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {
            "research": "research",
            "analyst": "analyst",
            "writer": "writer",
            "end": END,
        },
    )

    graph.add_edge("research", "analyst")
    graph.add_edge("analyst", "writer")
    graph.add_edge("writer", "reviewer")

    graph.add_conditional_edges(
        "reviewer",
        route_after_review,
        {
            "reflection": "reflection",
            END: END,
        },
    )

    graph.add_edge("reflection", "supervisor")

    return graph.compile()


def test_e2e_first_draft_approved():
    supervisor = Mock(
        return_value={"next_action": "writer"}
    )
    writer = Mock(
        return_value={
            "draft": "My first LinkedIn draft.",
            "attempt": 1,
        }
    )
    reviewer = Mock(
        return_value={
            "is_approved": True,
            "reviewer_feedback": "Ready to publish.",
            "failed_criteria": [],
            "review_confidence": 0.98,
        }
    )
    reflection = Mock(
        return_value={
            "reflection": "",
            "attempt_messages": [],
        }
    )

    graph = build_e2e_graph(
        supervisor, writer, reviewer, reflection
    )

    result = graph.invoke(make_state())

    assert result["draft"] == "My first LinkedIn draft."
    assert result["is_approved"] is True
    assert writer.call_count == 1
    assert reviewer.call_count == 1
    assert reflection.call_count == 0


def test_e2e_rejected_draft_is_revised_and_approved():
    supervisor = Mock(
        side_effect=[
            {"next_action": "writer"},
            {"next_action": "writer"},
        ]
    )

    writer = Mock(
        side_effect=[
            {
                "draft": "First draft with a weak hook.",
                "attempt": 1,
            },
            {
                "draft": "Improved draft with a stronger hook.",
                "attempt": 2,
            },
        ]
    )

    reviewer = Mock(
        side_effect=[
            {
                "is_approved": False,
                "reviewer_feedback": "The hook is too weak.",
                "failed_criteria": ["weak_hook"],
                "review_confidence": 0.90,
            },
            {
                "is_approved": True,
                "reviewer_feedback": "The revision is strong.",
                "failed_criteria": [],
                "review_confidence": 0.98,
            },
        ]
    )

    reflection = Mock(
        return_value={
            "reflection": "Open with a specific, compelling insight.",
            "attempt_messages": [],
        }
    )

    graph = build_e2e_graph(
        supervisor, writer, reviewer, reflection
    )

    result = graph.invoke(make_state())

    assert result["draft"] == "Improved draft with a stronger hook."
    assert result["is_approved"] is True
    assert result["attempt"] == 2
    assert writer.call_count == 2
    assert reviewer.call_count == 2
    assert reflection.call_count == 1
    assert supervisor.call_count == 2
