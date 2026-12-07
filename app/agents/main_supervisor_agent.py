
from typing import Literal

from pydantic import BaseModel, Field

from app.llm.groq import get_llm2, get_llm


class RoutingDecision(BaseModel):
    operation: Literal["ingest", "query"] = Field(
        description="Whether the user wants to ingest new content or ask a question."
    )

    route: Literal["vissistant", "multiagenticai", "both"] = Field(
        description="Choose which agents should handle a query."
    )

    reason: str = Field(
        description="Brief explanation for the routing decision."
    )


llm = get_llm()
#router_llm = llm.with_structured_output(RoutingDecision)
router_llm = llm.with_structured_output(
    RoutingDecision,
    method="json_schema",
    strict=True
)

def main_supervisor(state: dict) -> dict:
    # Ingestion is explicitly selected by the entry point.
    if state.get("operation") == "ingest":
        return {
            "operation": "ingest",
            "route": "vissistant"
        }

        # If a collection is selected, retrieve from Vissistant.
    if state.get("collection_names") or state.get("collection_name"):
        return {"operation": "query", "route": "vissistant"}
   

    question = state["question"]

    decision = router_llm.invoke(
        f"""
        You are the routing supervisor of an Agentic RAG system.

        Decide which agents should handle the user's question.

        Available agents:

        1. vissistant:
           Vissistant is responsible for retrieving information from:
            - YouTube videos
            - Audio and video recordings
            - Meeting transcripts
            - Uploaded documents such as PDF, DOCX, and TXT files

            Use Vissistant when the user asks questions about previously ingested content like video, transcript or document.

        2. multiagenticai:
           Uses external research and web search.

        3. both:
           Uses transcript, document retrieval and external research together.

        User question:
        {question}

        Rules: 
        
        - Questions about existing videos or meetings or documents use vissistant.
        - External research questions use multiagenticai.
        - Use both when both sources add meaningful value.
        - Do not assume transcript, document content exists without searching.

        Return a structured routing decision.
        """
    )

    return {
        "operation": "query",
        "route": decision.route
    }
#- If no collection is mentioned first try to check with vissistant.