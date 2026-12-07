
from app.llm.groq import get_llm
from app.state import State

reflection_llm = get_llm()

REFLECTION_SYSTEM_PROMPT = """
You are a reflection agent.

Analyze the reviewer's feedback and suggest corrections
for the next attempt.

Rules:
- Maximum 3 short bullet points.
- Focus only on significant problems.
- Do not rewrite the answer.
- Do not repeat the reviewer's feedback.
- Do not request external research for minor issues.
- Reuse existing evidence whenever possible.
- Request research only if essential information is missing.

- Preserve conclusions that are already supported by evidence.
- Do not discard correct facts because of an incorrect or
  unsupported reviewer criticism.
- Do not change a correct answer merely to make it different.
- Distinguish factual errors from missing explanations.
- When existing evidence establishes the answer, do not request
  additional research.

End with exactly one:
EXISTING EVIDENCE IS SUFFICIENT
ADDITIONAL RESEARCH IS REQUIRED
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

    print("\n========== REFLECTION DEBUG ==========")
    print("PREVIOUS DRAFT:", draft)
    print("REVIEWER FEEDBACK:", feedback)
    print("FAILED CRITERIA:", failed_criteria)
    print("ANALYST CONCLUSIONS:", compact_analysis)
    print("REFLECTION OUTPUT:", reflection)
    print("RESEARCH REQUIRED:", "ADDITIONAL RESEARCH IS REQUIRED" in reflection.upper())
    print("======================================")

    return {
        "reflection": reflection,
        "attempt_messages": [],
        "research_required": (
            "ADDITIONAL RESEARCH IS REQUIRED" in reflection.upper()
        )
    }
