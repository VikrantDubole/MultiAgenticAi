#Reviewer
from pydantic import BaseModel, Field
from typing import List
from app.llm.groq import get_llm
from app.state import State
from langgraph.graph import END

reviewer_llm = get_llm()
class ReviewResult(BaseModel):
    approved: bool
    failed_criteria: List[str]
    feedback: str
    confidence: float = Field(
        default=0.5,
        ge=0,
        le=1,
        description="Confidence in the evaluation from 0 to 1. Use 0.5 if uncertain."
    )

structured_revier = reviewer_llm.with_structured_output(ReviewResult,method="json_schema")

REVIEWER_SYSTEM_PROMPT =  """
You are a practical reviewer for an Agentic RAG system.

MULTI-HOP REASONING:
- Verify connections between entities across multiple evidence sources.
- Recognize that a person may appear under different names,
  including a later-life or married name.
- Do not treat different name forms as different people
  without evidence.
- Evaluate the complete reasoning chain, not isolated sentences.
- Do not reject an answer when the evidence establishes
  the required connection.

Check:
1. Does the answer address the user's question?
2. Are its important factual claims supported by evidence?
3. Does it avoid fabricated facts and citations?
4. Is it clear and useful?

Rules:
- Approve answers that adequately answer the question.
- Reject only significant factual errors, fabricated claims,
  or answers that miss the question.
- Do not reject for minor omissions or formatting.
- Do not demand external research when supplied evidence is sufficient.
- Accept concise answers when they answer the question.
- Do not demand citations for every sentence.
- If evidence has limitations, accept an answer that states them honestly.

IMPORTANT OUTPUT RULES:
- Always return all four fields:
  approved, failed_criteria, feedback, confidence.
- confidence must be a number between 0 and 1.
- feedback must be concise (maximum 3 sentences).
- Do not repeat the same criticism.
- Evaluate the answer against the actual question and evidence.
- Return only the structured result.

Give brief, actionable feedback.
"""

#These are agents


def reviewer_node(state: State) -> dict:
    draft = state.get("draft", "")
    question = state.get("question") or state.get("topic", "")

    transcript_evidence = state.get("transcript_evidence", [])

    if isinstance(transcript_evidence, list):
        transcript_evidence = transcript_evidence[:6]
    else:
        transcript_evidence = str(transcript_evidence)[:1500]

    if not draft.strip():
        return {
            "reviewer_feedback": "No answer was provided for review.",
            "failed_criteria": ["missing_answer"],
            "review_confidence": 1.0,
            "is_approved": False,
        }

    analysis = state.get("analysis", {})
    research_findings = state.get("research_findings", [])

    # Keep only a small amount of external research.
    if isinstance(research_findings, list):
        research_findings = research_findings[:2]
    else:
        research_findings = str(research_findings)[:1500]

    # Compact analyst conclusions.
    if isinstance(analysis, dict):
        compact_analysis = {
            key: value[:3] if isinstance(value, list) else value
            for key, value in analysis.items()
        }
    else:
        compact_analysis = str(analysis)[:2000]

    prompt = f"""
QUESTION:
{question[:500]}

DRAFT ANSWER:
{draft[:2500]}

ANALYST CONCLUSIONS:
{compact_analysis}

RESEARCH EVIDENCE:
{research_findings}

TRANSCRIPT EVIDENCE:
{transcript_evidence}

Evaluate factual grounding, relevance, citation accuracy,
contradictions, completeness, and clarity.

Do not invent evidence.
Return your structured evaluation.
"""

    review = structured_revier.invoke(
        [
            ("system", REVIEWER_SYSTEM_PROMPT),
            ("human", prompt)
        ]
    )

    print("\n========== REVIEWER RESULT ==========")
    print(review.model_dump())
    print("=====================================")

    return {
        "reviewer_feedback": review.feedback,
        "failed_criteria": review.failed_criteria,
        "review_confidence": review.confidence,
        "is_approved": review.approved
    }




def route_after_review(state:State):
    if state["is_approved"]:
        print("Post has been approved")
        return END
    return "reflection"