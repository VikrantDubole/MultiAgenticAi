
import json
import os
from dotenv import load_dotenv
from app.llm.groq import get_llm
from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
)
from app.state import State
from app.agents.writer_agent import WRITER_SYSTEM_PROMPT
import json
load_dotenv()

writer_llm = get_llm()


from langchain_core.messages import SystemMessage, HumanMessage


def _compact_context(value, max_chars: int) -> str:
    """Serialize context and enforce a maximum character budget."""
    if value is None:
        return ""

    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            text = str(value)

    if len(text) > max_chars:
        return text[:max_chars] + "...[truncated]"

    return text


def writer_node_small(state: State) -> dict:
    """Write a new post or revise it using only relevant context."""

    topic = _compact_context(state.get("topic", ""), 300)
    attempt = state.get("attempt", 0) + 1

    previous_draft = _compact_context(state.get("draft", ""), 1400)
    reviewer_feedback = _compact_context(
        state.get("reviewer_feedback", ""), 900
    )
    reflection = _compact_context(state.get("reflection", ""), 600)

    raw_findings = state.get("research_findings", []) or []

    if isinstance(raw_findings, list):
        research_findings = [
            _compact_context(item, 500)
            for item in raw_findings[:5]
        ]
    else:
        research_findings = [_compact_context(raw_findings, 1500)]

    analysis = _compact_context(state.get("analysis", {}), 900)

    # First attempt: include the research and analysis needed to write well.
    if not previous_draft or not reviewer_feedback:
        user_message = f"""
Write a LinkedIn post about the following topic.

TOPIC:
{topic}

KEY RESEARCH:
{research_findings}

ANALYST CONCLUSIONS:
{analysis}

Requirements:
- Use relevant evidence from the supplied context.
- Do not invent facts, statistics, or sources.
- Write a clear, engaging LinkedIn post.
"""
    else:
        # Revision: do not resend all research by default.
        user_message = f"""
Revise the existing LinkedIn post.

TOPIC:
{topic}

PREVIOUS DRAFT:
{previous_draft}

REVIEWER FEEDBACK:
{reviewer_feedback}

REFLECTION STRATEGY:
{reflection}

Address the reviewer's and reflection concerns directly.
Preserve useful content from the previous draft.
Do not invent facts, statistics, or sources.
"""

        # Include evidence only if the reviewer flags a factual/evidence issue.
        feedback_lower = reviewer_feedback.lower()
        evidence_keywords = (
            "evidence",
            "source",
            "citation",
            "fact",
            "factual",
            "accuracy",
            "unsupported",
            "verify",
            "research",
            "statistic",
            "claim",
        )

        if any(keyword in feedback_lower for keyword in evidence_keywords):
            user_message += f"""

RELEVANT AVAILABLE RESEARCH:
{research_findings}
"""

    # Only these two messages are sent to the LLM.
    # Accumulated graph history is not sent automatically.
    llm_messages = [
        SystemMessage(content=WRITER_SYSTEM_PROMPT),
        HumanMessage(content=user_message),
    ]

    response = writer_llm.invoke(llm_messages)

    current_attempt_messages = llm_messages + [response]

    return {
        "draft": response.content,
        "messages": current_attempt_messages,
        "attempt_messages": current_attempt_messages,
        "attempt": attempt,
    }
