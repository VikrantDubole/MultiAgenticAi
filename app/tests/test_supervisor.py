
import pytest

from app.agents.supervisor_agent import supervisor, route_from_supervisor


def make_state(**overrides):
    """Create a complete, predictable initial graph state."""

    state = {
        "topic": "How AI agents improve software development",
        "messages": [],
        "attempt_messages": [],

        "research_findings": [],
        "research_required": False,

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

        "next_action": "writer",
    }

    state.update(overrides)
    return state


def test_approved_post_ends_workflow():
    state = make_state(is_approved=True)

    result = supervisor(state)

    assert result["next_action"] == "end"


def test_maximum_attempts_ends_workflow():
    state = make_state(
        attempt=3,
        max_attempts=3,
        is_approved=False,
    )

    result = supervisor(state)

    assert result["next_action"] == "end"


def test_explicit_research_requirement_takes_priority():
    state = make_state(
        research_required=True,
        research_findings=[
            {"query": "old query", "summary": "Old findings", "sources": []}
        ],
    )

    result = supervisor(state)

    assert result["next_action"] == "research"
    assert result["analysis_required"] is True


def test_research_without_analysis_routes_to_analyst():
    state = make_state(
        research_findings=[
            {
                "query": "AI agent trends",
                "summary": "Example research findings",
                "sources": [],
            }
        ],
        analysis={},
        analysis_required=False,
    )

    result = supervisor(state)

    assert result["next_action"] == "analyst"


def test_router_returns_action_from_state():
    state = make_state(next_action="reflection")

    assert route_from_supervisor(state) == "reflection"

