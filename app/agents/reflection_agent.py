from app.llm.groq import get_llm
from app.state import State

reflection_llm = get_llm()

REFLECTION_SYSTEM_PROMPT = """
        You are a self-reflection agent.

        Your job is NOT to rewrite the LinkedIn post.

        Analyze why the previous draft failed based on:
       1. The original topic and writing requirements.
        2. The previous draft.
        3. The reviewer's feedback.
        4. The reviewer's failed criteria.

        Produce a concise reflection that helps the writer improve its next attempt.

        Your reflection must contain:

        WHAT WENT WRONG:
        - specific mistakes in the previous draft

        WHY IT HAPPENED:
        - likely reasoning or writing mistakes that caused those problems

        NEXT ATTEMPT STRATEGY:
        - concrete changes the writer should make

        AVOID:
        - mistakes that must not be repeated

        Do not write the new LinkedIn post."""

def reflection_node(state:State)->dict:

    topic = state.get("topic", "")
    draft = state.get("draft","")
    feedback=state.get("reviewer_feedback","")
    failed_criteria = state.get("failed_criteria","")
    prompt = f"""
    Original topic:
    {topic}

    Previous LinkedIn draft:

    {draft}

    WRITING REQUIREMENTS:
    - Strong hook.
    - One clear takeaway.
    - Short, readable paragraphs.
    - Approximately 150-200 words.
    - Ends with a question or call to action.
    - Professional, human tone.
    - No hashtags.

    REVIEWER'S FAILED CRITERIA:
    {failed_criteria}

    Reviewer feedback:

    {feedback}

    Reflect on why this attempt failed and create a concrete
    strategy for the next writing attempt. Do not write the new post.
    """

    response = reflection_llm.invoke([
        ("system", REFLECTION_SYSTEM_PROMPT),
        ("human", prompt)
    ])

    reflection = response.content.strip()

    #print(f"SELF_REFLECTION")
    #print(reflection)
    return{
        "reflection":reflection,
        # IMPORTANT:start fresh ReAct context on next writer attempt
        "attempt_messages": []
    }