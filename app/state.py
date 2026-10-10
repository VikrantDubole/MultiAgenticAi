#State
from typing import TypedDict,Literal
from typing import Annotated
from langgraph.graph.message import add_messages
class State(TypedDict):
    topic : str
    #this as we dont want to feed all the message history to llm in every attempt
    messages : Annotated[list, add_messages]  #History for writer 
    # Tracks where the current attempt began
    attempt_messages:list

     # Research
    research_findings: list
    research_required: bool

    # Analysis
    analysis: dict
    analysis_required: bool

    #writer
    draft: str

    #review
    reviewer_feedback : str

    # Supervisor
    next_action: Literal[
        "research",
        "analyst",
        "writer",
        "end"
    ]

    is_approved : bool
    attempt : int
    max_attempts:int

    # research_findings: list[dict[str, Any]]
    # research_needed
    # reason
    # errors: list[str]

    #reflection
    reflection :str
    failed_criteria: list[str]
    review_confidence: float
    
    
