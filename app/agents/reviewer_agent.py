#Reviewer
from pydantic import BaseModel, Field
from typing import List
from app.llm.groq import get_llm
from app.state import State
from langgraph.graph import END

reviewer_llm = get_llm()
class ReviewResult(BaseModel):
    approved: bool = Field(
        description="Whether the LinkedIn post is publish-ready"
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
        You are a strict LinkedIn content reviewer.

        Evaluate the post against these criteria:

        1. Strong hook in the first line
        2. One clear, valuable takeaway
        3. Easy to skim using short paragraphs
        4. Roughly 150-200 words
        5. Ends with an engaging question or CTA
        6. Professional but human tone
        7. No hashtags

        Evaluation rules:
        - Count the words instead of guessing.
        - Approve only when all important criteria are satisfied.
        - Do not reject a good draft for minor stylistic preferences.
        - Do not invent problems that are not present in the draft.
        - If approved, return an empty failed_criteria list.
        - If rejected, identify the specific failures and give actionable feedback.
        - Confidence must reflect how certain you are about your verdict.

        Approve only if the post genuinely meets all important criteria.

        When identifying failed criteria, use labels such as:

        - weak_hook
        - unclear_takeaway
        - poor_readability
        - invalid_word_count
        - weak_cta
        - unnatural_tone
        - hashtags_present

        Provide concise and actionable feedback.
        """
#These are agents
def reviewer_node(state:State)->dict:

    """Reviews the draft and decide, approve or reject with feedback """
    draft = state.get("draft","")

    if not draft.strip():
        return { 
            "reviewer_feedback": "No draft was provided for review.",
            "failed_criteria": ["missing_draft"],
            "review_confidence": 1.0,
            "is_approved": False,

        }

    prompt = (
        f"Review this LinkedIn draft and provide a honest feedback \n {draft} \n"
    )
    

    review = structured_revier.invoke(
        [("system",REVIEWER_SYSTEM_PROMPT), ("human",prompt)]
    )

    verdict = "APPROVED" if review.approved else "REJECTED"
    # print(f"VERDICT: {verdict}")
    # print(f"Failed criteria: {review.failed_criteria}")
    # print(f"Feedback: {review.feedback}")
    # print(f"Confidence: {review.confidence}")

    return {
        "reviewer_feedback" : review.feedback,
        "failed_criteria": review.failed_criteria,
        "review_confidence": review.confidence,
        "is_approved": review.approved
    }


def route_after_review(state:State):
    if state["is_approved"]:
        print("Post has been approved")
        return END
    return "reflection"