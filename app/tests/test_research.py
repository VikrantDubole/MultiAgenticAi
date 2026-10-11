
import pytest
from unittest.mock import AsyncMock, patch

from app.agents.research_agent import research_agent


def make_state(**overrides):
    state = {
        "topic": "How AI agents improve software development",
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
    state.update(overrides)
    return state


@pytest.mark.asyncio
async def test_research_agent_returns_expected_state_updates():
    """Research should return findings and clear the research flag."""

    fake_result = {
        "query": "AI agents software development",
        "summary": "AI agents can automate multi-step development tasks.",
        "sources": [],
    }

    with (
        patch(
            "app.agents.research_agent.call_research_tool",
            new_callable=AsyncMock,
            return_value=fake_result,
        ),
        patch(
            "app.agents.research_agent.get_llm"
        ) as mock_get_llm,
    ):
        # The research agent uses an LLM to create its research plan.
        mock_planner = mock_get_llm.return_value.with_structured_output.return_value
        mock_planner.invoke.return_value = type(
            "ResearchPlanMock",
            (),
            {"queries": ["AI agents software development"]},
        )()

        result = await research_agent(make_state())

    assert "research_findings" in result
    assert isinstance(result["research_findings"], list)
    assert result["research_required"] is False
