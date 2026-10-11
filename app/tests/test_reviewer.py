
from unittest.mock import patch, MagicMock

from app.agents.reviewer_agent import (
    reviewer_node,
    route_after_review,
    ReviewResult,
)
from langgraph.graph import END


def make_state(**overrides):
    """Create a test state for the Reviewer Agent."""
    state = {
        "topic": "How AI agents improve software development",
        "messages": [],
        "attempt_messages": [],
        "research_findings": [],
        "research_required": False,
        "analysis": {},
        "analysis_required": False,
        "draft": (
            "AI is changing how software gets built.\n\n"
            "Automating repetitive tasks gives developers more time "
            "to solve meaningful problems.\n\n"
            "The opportunity is not just generating more code. "
            "It is improving how teams design, build, and deliver software.\n\n"
            "How are you using AI in your development workflow?"
        ),
        "reviewer_feedback": "",
        "failed_criteria": [],
        "review_confidence": 0.0,
        "is_approved": False,
        "reflection": "",
        "attempt": 1,
        "max_attempts": 3,
        "next_action": "writer",
    }
    state.update(overrides)
    return state


def make_review(
    approved=True,
    failed_criteria=None,
    feedback="The post is ready to publish.",
    confidence=0.95,
):
    """Create a valid ReviewResult object for the mock."""
    return ReviewResult(
        approved=approved,
        failed_criteria=failed_criteria or [],
        feedback=feedback,
        confidence=confidence,
    )


def test_reviewer_approves_good_draft():
    fake_review = make_review()

    with patch(
        "app.agents.reviewer_agent.structured_revier"
    ) as mock_reviewer:
        mock_reviewer.invoke.return_value = fake_review

        result = reviewer_node(make_state())

    assert result["is_approved"] is True
    assert result["failed_criteria"] == []
    assert result["reviewer_feedback"] == "The post is ready to publish."
    assert result["review_confidence"] == 0.95

    mock_reviewer.invoke.assert_called_once()


def test_reviewer_rejects_draft_with_failures():
    fake_review = make_review(
        approved=False,
        failed_criteria=["weak_hook", "invalid_word_count"],
        feedback="Strengthen the hook and expand the post.",
        confidence=0.91,
    )

    with patch(
        "app.agents.reviewer_agent.structured_revier"
    ) as mock_reviewer:
        mock_reviewer.invoke.return_value = fake_review

        result = reviewer_node(make_state())

    assert result["is_approved"] is False
    assert result["failed_criteria"] == [
        "weak_hook",
        "invalid_word_count",
    ]
    assert result["reviewer_feedback"] == (
        "Strengthen the hook and expand the post."
    )
    assert result["review_confidence"] == 0.91


def test_reviewer_handles_missing_draft_without_calling_llm():
    with patch(
        "app.agents.reviewer_agent.structured_revier"
    ) as mock_reviewer:
        result = reviewer_node(make_state(draft="   "))

    assert result["is_approved"] is False
    assert result["failed_criteria"] == ["missing_draft"]
    assert result["reviewer_feedback"] == (
        "No draft was provided for review."
    )
    assert result["review_confidence"] == 1.0

    # Missing drafts should be rejected without an LLM call.
    mock_reviewer.invoke.assert_not_called()


def test_router_sends_approved_post_to_end():
    state = make_state(is_approved=True)

    assert route_after_review(state) == END


def test_router_sends_rejected_post_to_reflection():
    state = make_state(is_approved=False)

    assert route_after_review(state) == "reflection"


def test_review_result_rejects_invalid_confidence():
    try:
        ReviewResult(
            approved=False,
            failed_criteria=["weak_hook"],
            feedback="Improve the hook.",
            confidence=1.5,
        )
    except ValueError:
        pass
    else:
        raise AssertionError(
            "ReviewResult should reject confidence outside 0 to 1."
        )
