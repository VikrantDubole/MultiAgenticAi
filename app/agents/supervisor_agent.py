from app.state import State
from typing import Literal
from pydantic import BaseModel, Field
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from app.llm.groq import get_llm

load_dotenv()


llm = get_llm()

#Strutured output
class SupervisorDecision(BaseModel):
    next_action: Literal[
        "writer",
        "research",
        "analyst",
        "end"
    ]

    reason: str = Field(
        description="Why this action should be taken"
    )



supervisor_llm = llm.with_structured_output(
   SupervisorDecision
)

def supervisor(state: State) -> State:
    """
    Supervisor decides what the system should do next.
    """
    evaluation_mode = state.get("evaluation_mode", False)
    attempt = state.get("attempt", 0)
    max_attempts = state.get("max_attempts", 3)

    is_approved = state.get("is_approved", False)

    topic = state.get("topic", "")
    research_findings = state.get("research_findings", [])
    research_required = state.get("research_required", False)

    analysis = state.get("analysis", {})
    analysis_required = state.get("analysis_required", False)

    draft = state.get("draft", "")
    reviewer_feedback = state.get("reviewer_feedback", "")
    reflection = state.get("reflection", "")

    # Prevent infinite loops.
   # Prevent infinite loops.
    if attempt >= max_attempts:
        return {"next_action": "end"}

    if is_approved:
        return {"next_action": "end"}
    
    transcript_evidence = state.get("transcript_evidence", [])
    has_evidence = bool(transcript_evidence or research_findings)

    # External research is explicitly required.
    if research_required and not evaluation_mode:
        return {
            "next_action": "research",
            "analysis_required": True
        }

    # If no evidence exists, gather external research.
    if not has_evidence and not evaluation_mode:
        return {
            "next_action": "research",
            "analysis_required": True
        }

    # Evidence exists, but analysis is missing or outdated.
    if not analysis or analysis_required:
        return {
            "next_action": "analyst"
        }
    if evaluation_mode and action == "research":
        action = "writer"
    
    
    # Build the context from the CURRENT workflow state.
    context = f"""
    You are the supervisor of an Agentic RAG question-answering system.

    Your responsibility is to decide which processing step is needed.

    Original question:
    {state["question"]}

    Transcript evidence:
    {state.get("transcript_evidence", [])}

    Web research findings:
    {state.get("research_findings", [])}

    Analysis:
    {state.get("analysis", {})}

    Reviewer feedback:
    {state.get("reviewer_feedback", "")}

    Reflection:
    {state.get("reflection", "")}

    Rules:
    - Route to research when external evidence is missing or insufficient.
    - Route to analyst when sufficient evidence exists but analysis is needed.
    - Route to writer when analysis is ready for the final answer.
    - Route to end when the answer is approved or maximum attempts are reached.
    - Never send the answer for writing before the required analysis is complete.
    - Do not repeatedly request research when sufficient evidence already exists or at most 3 times.

    Return the appropriate next action.
    """

    decision = supervisor_llm.invoke(context)
    action = decision.next_action

    # 6. HARD GUARD: analyst cannot run without research.
    # Recover safely if the LLM selects an invalid action.
    if action == "analyst" and not has_evidence:
        action = "research"

    # New research makes the previous analysis potentially stale.
    updates = {"next_action": action}

    if action == "research":
        updates["analysis_required"] = True

    return updates



def route_from_supervisor(state:State):
    return state["next_action"]