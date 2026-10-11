
from unittest.mock import patch

from langchain_core.messages import AIMessage

from app.agents.reflection_agent import reflection_node


def make_state(**overrides):
    state = {
        "topic": "How generative AI is changing software development",
        "messages": [],
        "attempt_messages": [
            ("human", "Previous attempt context")
        ],
        "research_findings": [
            "AI tools are increasingly used for coding assistance."
        ],
        "research_required": False,
        "analysis": {},
        "analysis_required": False,
        "draft": (
            "AI is changing software development. It helps developers "
            "write code faster. AI is useful for many things."
        ),
        "reviewer_feedback": (
            "The opening is weak, the takeaway is vague, "
            "and the post needs a stronger call to action."
        ),
        "failed_criteria": [
            "weak_hook",
            "unclear_takeaway",
            "missing_call_to_action",
        ],
        "reflection": "",
        "attempt": 1,
        "max_attempts": 3,
        "is_approved": False,
        "review_confidence": 0.9,
        "next_action": "writer",
    }

    state.update(overrides)
    return state


def test_reflection_generates_strategy():
    reflection_text = """
    WHAT WENT WRONG:
    The opening was generic and the takeaway was vague.

    WHY IT HAPPENED:
    The draft focused on broad benefits without a specific insight.

    NEXT ATTEMPT STRATEGY:
    Start with a concrete observation and develop one clear takeaway.

    AVOID:
    Generic statements and a missing call to action.
    """

    with patch(
        "app.agents.reflection_agent.reflection_llm"
    ) as mock_llm:
        mock_llm.invoke.return_value = AIMessage(
            content=reflection_text
        )

        result = reflection_node(make_state())

    assert result["reflection"] == reflection_text.strip()
    mock_llm.invoke.assert_called_once()


def test_reflection_uses_reviewer_feedback():
    state = make_state(
        reviewer_feedback="The post lacks a concrete example."
    )

    with patch(
        "app.agents.reflection_agent.reflection_llm"
    ) as mock_llm:
        mock_llm.invoke.return_value = AIMessage(
            content="Use a concrete example in the next attempt."
        )

        reflection_node(state)

        call_args = mock_llm.invoke.call_args
        messages = call_args.args[0]

    human_prompt = messages[1][1]

    assert "The post lacks a concrete example." in human_prompt
    assert "weak_hook" in human_prompt


def test_reflection_resets_attempt_messages():
    with patch(
        "app.agents.reflection_agent.reflection_llm"
    ) as mock_llm:
        mock_llm.invoke.return_value = AIMessage(
            content="Improve the hook and clarify the takeaway."
        )

        result = reflection_node(make_state())

    assert result["attempt_messages"] == []


def test_reflection_does_not_rewrite_the_draft():
    original_draft = "The original draft must remain unchanged."

    with patch(
        "app.agents.reflection_agent.reflection_llm"
    ) as mock_llm:
        mock_llm.invoke.return_value = AIMessage(
            content=(
                "The draft lacks specificity. "
                "Use a concrete example in the next attempt."
            )
        )

        result = reflection_node(make_state(draft=original_draft))

    assert "draft" not in result
    assert result["reflection"] != original_draft


def test_reflection_does_not_increment_attempt():
    state = make_state(attempt=2)

    with patch(
        "app.agents.reflection_agent.reflection_llm"
    ) as mock_llm:
        mock_llm.invoke.return_value = AIMessage(
            content="Make the next draft more specific."
        )

        result = reflection_node(state)

    assert "attempt" not in result


def test_reflection_strips_whitespace():
    with patch(
        "app.agents.reflection_agent.reflection_llm"
    ) as mock_llm:
        mock_llm.invoke.return_value = AIMessage(
            content="  Improve the hook and CTA.  \n"
        )

        result = reflection_node(make_state())

    assert result["reflection"] == "Improve the hook and CTA."
