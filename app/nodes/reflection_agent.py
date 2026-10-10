REFLECTION_SYSTEM_PROMPT = """
        You are a self-reflection agent.

        Your job is NOT to rewrite the LinkedIn post.

        Analyze why the previous draft failed based on:
        1. The draft itself
        2. The reviewer's feedback
        3. The original writing requirements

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
    draft = state['draft']
    feedback=state['reviewer_feedback']
    prompt = f"""
    Previous LinkedIn draft:

    {draft}

    Reviewer feedback:

    {feedback}

    Reflect on why this attempt failed and create a concrete
    strategy for the next writing attempt.
    """

    response = reflection_llm.invoke([
        ("system", REFLECTION_SYSTEM_PROMPT),
        ("human", prompt)
    ])
    reflection = response.content.strip()
    print(f"SELF_REFLECTION")
    print(reflection)
    return{
        "reflection":reflection,
        # IMPORTANT:start fresh ReAct context on next writer attempt
        "attempt_messages": []
    }