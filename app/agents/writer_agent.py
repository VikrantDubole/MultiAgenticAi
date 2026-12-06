import os
from dotenv import load_dotenv
from app.llm.groq import get_llm
from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
)
from app.state import State
load_dotenv()

writer_llm = get_llm()

#Nodes
WRITER_SYSTEM_PROMPT = """
You are the answer-generation agent in an Agentic RAG system.

Your task is to produce an accurate, clear, and useful answer
to the user's original question.

Instructions:
1. Answer the question directly.
2. Use the supplied analyst conclusions and evidence.
3. Prefer relevant, high-quality evidence.
4. Preserve source references, URLs, and timestamps when available.
5. Never invent facts, citations, timestamps, or sources.
6. If sources contradict each other, explain the disagreement.
7. If evidence is insufficient, clearly state the limitation.
8. Do not add unrelated information.
9. Do not write LinkedIn posts, introductions, hooks, or calls to action.
10. Keep the answer concise but sufficiently informative.

Return only the final answer in clear Markdown.
"""


def writer_node(state: State)->dict:
    
    """Generate an evidence-grounded answer or revise a rejected answer."""
    question = state.get("question") or state.get("topic", "")
    attempt = state.get("attempt", 0) + 1

    research_findings = state.get("research_findings", [])[:5]
    analysis = state.get("analysis", {})
    previous_draft = state.get("draft", "")
    reviewer_feedback = state.get("reviewer_feedback", "")
    reflection = state.get("reflection", "")

    user_message = f"""
            Answer the user's question:

            USER QUESTION:
            {question}

            TRANSCRIPT EVIDENCE:
            {state.get("transcript_evidence", [])}

            EXTERNAL RESEARCH:
            {research_findings}

            ANALYST'S ANALYSIS:
            {analysis}"""

    # Add revision instructions after a previous rejection.
    if previous_draft and reviewer_feedback:
        
        user_message += f"""

        PREVIOUS DRAFT:
        {previous_draft}

        REVIEWER FEEDBACK:
        {reviewer_feedback}

        SELF-REFLECTION:
        {reflection}

        Revise the previous draft. Address every reviewer concern,
        follow the reflection strategy, and avoid repeating mistakes.
        Use the supplied research. Request further research through
        the workflow if essential evidence is missing.
        """

    messages = [
        SystemMessage(content= WRITER_SYSTEM_PROMPT),
        HumanMessage(content=user_message)
    ]

    response = writer_llm.invoke(messages)
  

    return {
       "draft": response.content,
        "messages" : messages + [response],
        #"messages" : [("human", user_message), ("ai",response.content)],  These are same
        # reset ONLY current-attempt context
        "attempt_messages": messages + [response],
        "attempt" : attempt,

    }