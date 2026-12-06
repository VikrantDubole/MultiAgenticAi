
from app.llm.groq import get_llm
from app.state import State

reflection_llm = get_llm()

REFLECTION_SYSTEM_PROMPT = """
You are a self-reflection agent in an Agentic RAG system.

Your job is to analyze why the previous answer was rejected.
Do NOT write or rewrite the final answer.

Evaluate:
1. The original question.
2. The previous answer.
3. The reviewer's feedback.
4. The failed review criteria.
5. The analyst's key conclusions.

Provide a concise and small reflection containing:

WHAT WENT WRONG:
- Specific problems in the previous answer.

WHY IT HAPPENED:
- Likely causes of those problems.

NEXT ATTEMPT STRATEGY:
- Concrete corrections for the next attempt.
- State whether existing evidence is sufficient.
- If insufficient, identify what additional research is needed.

End with exactly one of these statements:
EXISTING EVIDENCE IS SUFFICIENT
ADDITIONAL RESEARCH IS REQUIRED

Never invent evidence or citations.
Do not write the final answer.
Keep the reflection concise.
"""


def reflection_node(state: State) -> dict:

    question = state.get("question") or state.get("topic", "")
    draft = state.get("draft", "")
    feedback = state.get("reviewer_feedback", "")
    failed_criteria = state.get("failed_criteria", [])

    analysis = state.get("analysis", {})

    # Keep only the most important analyst conclusions.
    if isinstance(analysis, dict):
        compact_analysis = {
            key: [
                item.get("statement", "")
                if isinstance(item, dict) else str(item)
                for item in value[:2]
            ]
            for key, value in analysis.items()
            if isinstance(value, list)
        }
    else:
        compact_analysis = str(analysis)[:1000]

    prompt = f"""
ORIGINAL QUESTION:
{question[:400]}

PREVIOUS ANSWER:
{draft[:1500]}

ANALYST CONCLUSIONS:
{compact_analysis}

FAILED REVIEW CRITERIA:
{failed_criteria[:5] if isinstance(failed_criteria, list) else str(failed_criteria)[:500]}

REVIEWER FEEDBACK:
{feedback[:800]}

Identify the problems and provide a concise correction strategy.
Do not repeat the previous answer.
"""

    response = reflection_llm.invoke([
        ("system", REFLECTION_SYSTEM_PROMPT),
        ("human", prompt)
    ])

    reflection = response.content.strip()

    return {
        "reflection": reflection,
        "attempt_messages": [],
        "research_required": (
            "ADDITIONAL RESEARCH IS REQUIRED" in reflection.upper()
        )
    }
