
from unittest.mock import Mock

from langgraph.graph import StateGraph, START, END

from app.state import State
from app.agents.supervisor_agent import route_from_supervisor
from app.agents.reviewer_agent import route_after_review


def make_state(**overrides):
    state = {
        "topic": "Generative AI in software development",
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


def build_test_graph(nodes):
    graph = StateGraph(State)

    for name, node in nodes.items():
        graph.add_node(name, node)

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


def test_graph_ends_when_post_is_approved():
    supervisor = Mock(return_value={"next_action": "writer"})
    writer = Mock(return_value={
        "draft": "A test LinkedIn post.",
        "attempt": 1,
    })
    reviewer = Mock(return_value={
        "is_approved": True,
        "reviewer_feedback": "Looks good.",
        "failed_criteria": [],
        "review_confidence": 0.98,
    })

    test_graph = build_test_graph({
        "supervisor": supervisor,
        "writer": writer,
        "research": Mock(),
        "analyst": Mock(),
        "reviewer": reviewer,
        "reflection": Mock(),
    })

    result = test_graph.invoke(make_state())

    assert result["is_approved"] is True
    assert result["draft"] == "A test LinkedIn post."
    assert result["attempt"] == 1
    assert writer.call_count == 1


def test_graph_routes_rejected_post_through_reflection():
    supervisor = Mock(side_effect=[
        {"next_action": "writer"},
        {"next_action": "end"},
    ])
    writer = Mock(return_value={
        "draft": "A draft needing improvement.",
        "attempt": 1,
    })
    reviewer = Mock(return_value={
        "is_approved": False,
        "reviewer_feedback": "Improve the hook.",
        "failed_criteria": ["weak_hook"],
        "review_confidence": 0.95,
    })
    reflection = Mock(return_value={
        "reflection": "Start with a stronger hook.",
        "attempt_messages": [],
    })

    test_graph = build_test_graph({
        "supervisor": supervisor,
        "writer": writer,
        "research": Mock(),
        "analyst": Mock(),
        "reviewer": reviewer,
        "reflection": reflection,
    })

    result = test_graph.invoke(make_state())

    assert result["is_approved"] is False
    assert result["reflection"] == "Start with a stronger hook."
    assert reflection.call_count == 1
    assert writer.call_count == 1


def test_graph_can_retry_after_reflection():
    supervisor = Mock(side_effect=[
        {"next_action": "writer"},
        {"next_action": "writer"},
    ])
    writer = Mock(side_effect=[
        {"draft": "First draft.", "attempt": 1},
        {"draft": "Improved second draft.", "attempt": 2},
    ])
    reviewer = Mock(side_effect=[
        {
            "is_approved": False,
            "reviewer_feedback": "Improve the hook.",
            "failed_criteria": ["weak_hook"],
            "review_confidence": 0.9,
        },
        {
            "is_approved": True,
            "reviewer_feedback": "Good improvement.",
            "failed_criteria": [],
            "review_confidence": 0.98,
        },
    ])
    reflection = Mock(return_value={
        "reflection": "Use a stronger opening.",
        "attempt_messages": [],
    })

    test_graph = build_test_graph({
        "supervisor": supervisor,
        "writer": writer,
        "research": Mock(),
        "analyst": Mock(),
        "reviewer": reviewer,
        "reflection": reflection,
    })

    result = test_graph.invoke(make_state())

    assert result["is_approved"] is True
    assert result["draft"] == "Improved second draft."
    assert result["attempt"] == 2
    assert writer.call_count == 2
    assert reviewer.call_count == 2
    assert reflection.call_count == 1


def test_graph_routes_directly_to_writer_when_no_research_needed():
    supervisor = Mock(return_value={"next_action": "writer"})
    writer = Mock(return_value={
        "draft": "Direct draft.",
        "attempt": 1,
    })
    reviewer = Mock(return_value={
        "is_approved": True,
        "reviewer_feedback": "",
        "failed_criteria": [],
        "review_confidence": 0.99,
    })

    test_graph = build_test_graph({
        "supervisor": supervisor,
        "writer": writer,
        "research": Mock(),
        "analyst": Mock(),
        "reviewer": reviewer,
        "reflection": Mock(),
    })

    result = test_graph.invoke(make_state())

    assert result["draft"] == "Direct draft."
    assert result["is_approved"] is True
    assert writer.call_count == 1
