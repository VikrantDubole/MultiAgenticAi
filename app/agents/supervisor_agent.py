from app.state import State
from typing import Literal
from pydantic import BaseModel, Field
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()


llm = ChatGroq(model="openai/gpt-oss-120b",temperature=0.2)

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
    if attempt >= max_attempts:
        return {
        "next_action": "end"
        }
    if is_approved:
        return {
            "next_action": "end",
        }
    
    if research_required:
        return {
            "next_action":"research",
            "analysis_required":True
          }
    
    if research_required and (not analysis or analysis_required):
        return {
                "next_action": "analyst",
              }      

    
    
    
    # Build the context from the CURRENT workflow state.
    context = f"""
        You are the Supervisor in a multi-agent LinkedIn content workflow.

        Your responsibility is to choose the next agent based on the
        current workflow state. Do not write the LinkedIn post yourself.

        Choose exactly one action:
        - research
        - analyst
        - writer
        - end

        CURRENT STATE

        Topic:
        {topic}

        Research findings available:
        {bool(research_findings)}

        Research required:
        {research_required}

        Analysis available:
        {bool(analysis)}

        Analysis required:
        {analysis_required}

        Current draft:
        {draft}

        Reviewer feedback:
        {reviewer_feedback}

        Reflection:
        {reflection}

        Current attempt:
        {attempt}

        Maximum attempts:
        {max_attempts}


        ROUTING PRIORITY

        1. TERMINATION
        Choose end if the post is approved or the maximum number of
        writing attempts has been reached.

        2. RESEARCH
        Choose research if essential factual evidence is missing,
        current information is required but unavailable, or the
        reviewer identifies a factual problem requiring new evidence.
        Do not research merely because the topic is interesting.
        Reuse existing findings when they are sufficient.

        3. ANALYSIS
        Choose analyst if usable research findings exist and the
        analysis is missing or explicitly needs to be refreshed.
        Do not choose analyst when no research findings exist.

        4. WRITING OR REVISION
        Choose writer if the research and analysis needed for the
        current task are available.
        For a rejected draft, use the reviewer feedback and reflection
        to guide revision. Do not repeat research or analysis unless
        there is a concrete reason to do so.

        5. UNRESOLVABLE TASK
        Choose end if the workflow cannot reasonably proceed.

        IMPORTANT
        - Follow the routing priority in order.
        - Do not choose an agent whose prerequisites are missing.
        - A normal writing-quality rejection should go to writer.
        - A rejection requiring new factual evidence should go to research.
        - After new research, route through analyst before writer.
        - Return exactly one valid action and a concise explanation.
        """

    decision = supervisor_llm.invoke(context)
    action = decision.next_action

    # 6. HARD GUARD: analyst cannot run without research.
    # Recover safely if the LLM selects an invalid action.
    if action == "analyst" and not research_findings:
        action = "research"

    # New research makes the previous analysis potentially stale.
    updates = {"next_action": action}

    if action == "research":
        updates["analysis_required"] = True

    return updates



def route_from_supervisor(state:State):
    return state["next_action"]