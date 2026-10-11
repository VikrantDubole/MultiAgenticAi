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
            You are an expert LinkedIn content writer.

            Write engaging, professional LinkedIn posts using the topic,
            research findings, and analysis provided to you.

            Rules:
            - Start with a strong hook.
            - Communicate one clear takeaway.
            - Use short, easy-to-skim paragraphs.
            - Aim for 150–200 words.
            - End with a question or call to action.
            - Do not use hashtags.
            - Do not invent statistics, facts, or sources.
            - Use research findings when relevant and available.
            - Distinguish evidence from interpretation.
            - If reviewer feedback is provided, address every point.
            - If self-reflection is provided, follow its improvement strategy.
            """

def writer_node(state: State)->dict:
    """Create a new LinkedIn post or revise a rejected draft."""

    topic = state.get("topic", "")
    attempt = state.get("attempt", 0) + 1

    research_findings = state.get("research_findings", [])[:5]
    analysis = state.get("analysis", {})
    previous_draft = state.get("draft", "")
    reviewer_feedback = state.get("reviewer_feedback", "")
    reflection = state.get("reflection", "")

    user_message = f"""
        Create a LinkedIn post about this topic:

        TOPIC:
        {topic}

        RESEARCH FINDINGS:
        {research_findings}

        ANALYST'S ANALYSIS:
        {analysis}
        """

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