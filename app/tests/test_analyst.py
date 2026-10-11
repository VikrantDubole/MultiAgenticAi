
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.agents.analyst_agent import analyst
from app.schemas.analyst_schema import AnalysisResult


def make_state(**overrides):
    state = {
        "topic": "How AI agents improve software development",
        "messages": [],
        "attempt_messages": [],
        "research_findings": [
            {
                "query": "AI agents in software development",
                "summary": (
                    "AI agents can automate multi-step tasks "
                    "in software development."
                ),
                "sources": [],
            }
        ],
        "research_required": False,
        "analysis": {},
        "analysis_required": True,
        "draft": "",
        "reviewer_feedback": "",
        "failed_criteria": [],
        "review_confidence": 0.0,
        "is_approved": False,
        "reflection": "",
        "attempt": 0,
        "max_attempts": 3,
        "next_action": "analyst",
    }
    state.update(overrides)
    return state


def make_fake_analysis():
    return {
        "key_findings": [
            "AI agents can automate multi-step tasks."
        ],
        "insights": [
            "Automation can reduce repetitive development work."
        ],
        "trends": [
            "Adoption of agentic workflows is increasing."
        ],
        "contradictions": [],
        "recommendations": [
            "Evaluate agents using measurable outcomes."
        ],
    }


def setup_mock_llm(fake_response):
    """Configure the synchronous factory and asynchronous LLM call."""
    mock_llm = MagicMock()
    mock_structured_llm = MagicMock()

    mock_llm.with_structured_output.return_value = mock_structured_llm
    mock_structured_llm.ainvoke = AsyncMock(return_value=fake_response)

    return mock_llm, mock_structured_llm


@pytest.mark.asyncio
async def test_analyst_returns_structured_analysis():
    fake_analysis = make_fake_analysis()
    fake_response = AnalysisResult(**fake_analysis)
    mock_llm, mock_structured_llm = setup_mock_llm(fake_response)

    with patch(
        "app.agents.analyst_agent.get_llm",
        return_value=mock_llm,
    ):
        result = await analyst(make_state())

    assert isinstance(result, dict)
    assert result["analysis"] == fake_analysis
    assert result["analysis_required"] is False
    mock_llm.with_structured_output.assert_called_once_with(
        AnalysisResult,
        method="json_mode",
    )
    mock_structured_llm.ainvoke.assert_awaited_once()


@pytest.mark.asyncio
async def test_analyst_returns_all_expected_fields():
    fake_analysis = make_fake_analysis()
    fake_response = AnalysisResult(**fake_analysis)
    mock_llm, _ = setup_mock_llm(fake_response)

    with patch(
        "app.agents.analyst_agent.get_llm",
        return_value=mock_llm,
    ):
        result = await analyst(make_state())

    analysis = result["analysis"]

    assert set(analysis) == {
        "key_findings",
        "insights",
        "trends",
        "contradictions",
        "recommendations",
    }

    for field in analysis:
        assert isinstance(analysis[field], list)
        assert all(isinstance(item, str) for item in analysis[field])


@pytest.mark.asyncio
async def test_analyst_clears_analysis_required_flag():
    fake_response = AnalysisResult(
        key_findings=["Agents automate tasks."],
        insights=["Automation can save time."],
        trends=["Adoption is growing."],
        contradictions=[],
        recommendations=["Track performance."],
    )
    mock_llm, _ = setup_mock_llm(fake_response)

    with patch(
        "app.agents.analyst_agent.get_llm",
        return_value=mock_llm,
    ):
        result = await analyst(
            make_state(analysis_required=True)
        )

    assert result["analysis_required"] is False
