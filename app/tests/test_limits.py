
from unittest.mock import patch
from app.agents.supervisor_agent import SupervisorDecision
from app.agents.supervisor_agent import supervisor, route_from_supervisor


def make_state(**overrides):
    state = {
        "topic": "Generative AI in software development",
        "messages": [],
        "attempt_messages": [],
        "research_findings": [],
        "research_required": False,
        "analysis": {},
        "analysis_required": False,
        "draft": "A draft for review.",
        "reviewer_feedback": "The hook needs improvement.",
        "next_action": "writer",
        "is_approved": False,
        "attempt": 1,
        "max_attempts": 3,
        "reflection": "Use a stronger hook.",
        "failed_criteria": ["weak_hook"],
        "review_confidence": 0.9,
    }
    state.update(overrides)
    return state


def test_supervisor_ends_when_max_attempts_reached():
    state = make_state(attempt=3, max_attempts=3, is_approved=False)

    result = supervisor(state)

    assert result["next_action"] == "end"


def test_supervisor_ends_when_post_is_approved():
    state = make_state(is_approved=True, attempt=1, max_attempts=3)

    result = supervisor(state)

    assert result["next_action"] == "end"


def test_supervisor_does_not_exceed_retry_limit():
    state = make_state(attempt=4, max_attempts=3, is_approved=False)

    result = supervisor(state)

    assert result["next_action"] == "end"



def test_supervisor_can_continue_when_attempts_remain():
    state = make_state(
        attempt=1,
        max_attempts=3,
        is_approved=False,
    )

    decision = SupervisorDecision(
        next_action="writer",
        reason="Revise the draft using reflection.",
    )

    with patch(
        "app.agents.supervisor_agent.supervisor_llm"
    ) as mock_llm:
        mock_llm.invoke.return_value = decision

        result = supervisor(state)

    assert result["next_action"] == "writer"



def test_route_from_supervisor_returns_selected_action():
    state = make_state(next_action="end")

    assert route_from_supervisor(state) == "end"
