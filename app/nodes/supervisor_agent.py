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
        "analyst"
        "end"
    ]

    reason: str = Field(
        description="Why this action should be taken"
    )


def supervisor(state: State) -> State:
    """
    Supervisor decides what the system should do next.
    """

    attempt = state.get("attempt", 0)
    max_attempts = state.get("max_attempts", 3)

    is_approved = state.get("is_approved", False)

     # Prevent infinite loops.
    if attempt >= max_attempts:
        return {
            "next_action": "end"
        }

    decision = llm.invoke(
        {
            "topic": State.get("topic", ""),
            "draft": State.get("draft", ""),
            "reviewer_feedback": State.get(
                "reviewer_feedback", ""
            ),
            "reflection": State.get(
                "reflection", ""
            ),
            "attempt": attempt,
            "max_attempts": max_attempts,
        }
    )

    return {
        "next_action": decision.next_action,
    }



def route_from_supervisor(state:State):
    return state["next_action"]