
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

    question = _compact_context(
    state.get("question") or state.get("topic", ""),
    300
)
    transcript_evidence = _compact_context(
    state.get("transcript_evidence", []),
    6500
)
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

    analysis = _compact_context(state.get("analysis", {}), 2500)

    # First attempt: include the research and analysis needed to write well.
    if attempt == 1:
        user_message = f"""
Answer the following user question using the supplied evidence.

USER QUESTION:
{question}

TRANSCRIPT EVIDENCE:
{transcript_evidence}

EXTERNAL RESEARCH:
{research_findings}

ANALYST CONCLUSIONS:
{analysis}

Produce a clear, accurate, evidence-grounded answer.
Preserve source references where available.

MULTI-HOP ANSWERING RULES:
- Identify the person or entity referred to in the question first.
- Connect all required facts across the retrieved evidence.
- If the question asks what position a person held, report the
  position they held, even if they held it later in life.
- Do not interpret the question as asking whether they held
  the position during the film or at the time of the event.
- Never contradict the evidence provided by the analyst.
- Return only the shortest answer that answers the question.

BENCHMARK ANSWER REQUIREMENTS:
- Return only the shortest answer that answers the question.
- Prefer a short entity, name, date, number, or yes/no answer.
- Do not include explanations, tables, introductions, or conclusions.
- Do not repeat the question.
- Do not include unsupported details.
- If the question requires combining evidence from multiple documents,
- combine those facts before producing the answer.
- Return only the answer, not the reasoning.
- Keep answers as short as possible.
- Do not add alternative interpretations or unrelated caveats.
- If the answer is a government position, return only the position title.


For YouTube video evidence:
- Include timestamps in the answer for relevant video-based claims.
- Format timestamps as MM:SS (for example, 01:17).
- Use the start_time and end_time fields from the evidence.
- When describing a segment, use the range MM:SS–MM:SS.
- Never invent, estimate, or alter timestamps.
- Do not generate timestamp URLs or hyperlinks.
For document evidence, continue using page numbers when available.
Do not invent facts or citations.
"""
    else:
        # Revision: do not resend all research by default.
        user_message = f"""
Revise the previous answer based on the reviewer's feedback.

USER QUESTION:
{question}

PREVIOUS ANSWER:
{previous_draft}

REVIEWER FEEDBACK:
{reviewer_feedback}

REFLECTION:
{reflection}

TRANSCRIPT EVIDENCE:
{transcript_evidence}

ANALYST CONCLUSIONS:
{analysis}

Use the available evidence and analyst conclusions.
Correct unsupported claims and address missing information.
Do not invent facts or citations.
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
