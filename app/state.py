
from typing import TypedDict, Literal, Annotated
from langgraph.graph.message import add_messages


class State(TypedDict):
    # Original user question
    question: str
    topic: str
    # Evidence from Vissistant
    transcript_evidence: list
    retriever_strategy: str
    # External research
    research_findings: list
    research_required: bool
    evaluation_mode: bool
    # Evidence analysis
    analysis: dict
    analysis_required: bool

    # Answer generation
    draft: str
    final_answer: str

    # Review
    reviewer_feedback: str
    review_confidence: float
    failed_criteria: list[str]

    # Supervisor
    next_action: Literal["research", "analyst", "writer", "end"]
    is_approved: bool

    # Revision tracking
    attempt: int
    max_attempts: int
    reflection: str

    # Conversation context
    messages: Annotated[list, add_messages]
    attempt_messages: list
