#Reviewer
from pydantic import BaseModel, Field
from typing import List
from app.llm.groq import get_llm
from app.state import State
from langgraph.graph import END

reviewer_llm = get_llm()
class ReviewResult(BaseModel):
    approved: bool = Field(
        description="Whether the answer is factually grounded and ready"
    )

    failed_criteria: List[str] = Field(
        description="List of criteria the draft failed"
    )

    feedback: str = Field(
        description="Concise explanation of what should be improved"
    )

    confidence: float = Field(
        ge=0,
        le=1,
        description="Confidence in the evaluation from 0 to 1"
    )

structured_revier = reviewer_llm.with_structured_output(ReviewResult,method="json_schema")

REVIEWER_SYSTEM_PROMPT = """
You are a strict quality reviewer for an Agentic RAG system.

Evaluate the generated answer against the original user question,
the available evidence, and the analyst conclusions.

Review criteria:
1. Does the answer directly address the original question?
2. Are factual claims supported by the supplied evidence?
3. Are source references and citations preserved accurately?
4. Does the answer avoid fabricated facts or sources?
5. Are contradictions and evidence gaps handled honestly?
6. Is the answer clear, coherent, and sufficiently complete?
7. Does it avoid irrelevant information?

Approval rules:
- Approve only when the answer is factually grounded and useful.
- Reject unsupported claims or fabricated citations.
- Reject answers that fail to address the question.
- Request additional evidence when existing evidence is insufficient.
- Request revision when the answer is unclear or incomplete.

Do not judge the answer using LinkedIn writing criteria.
"""

#These are agents


def reviewer_node(state: State) -> dict:
    draft = state.get("draft", "")
    question = state.get("question") or state.get("topic", "")

    transcript_evidence = state.get("transcript_evidence", [])

    if isinstance(transcript_evidence, list):
        transcript_evidence = transcript_evidence[:2]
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