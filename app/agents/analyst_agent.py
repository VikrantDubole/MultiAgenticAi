from app.state import State
from app.llm.groq import get_llm
from app.schemas import analyst_schema

async def analyst(state:State)->dict:

    llm = get_llm()
    analyst = llm.with_structured_output(analyst_schema)

    research_findings = state.get("research_findings",[])

    if not research_findings:
        return {
            state["analysis"]: [],
            state["analysis_required"]:"False"
        } 

    response = await analyst.ainvoke(
        f"""
            You are an expert research analyst.

            Analyze the research findings below.

            Your job is to:

            1. Identify the most important factual findings.
            2. Interpret what those findings mean.
            3. Identify meaningful trends.
            4. Identify contradictions between sources.
            5. Provide useful recommendations for creating a high-quality LinkedIn post.

            Do NOT invent facts.

            Only make claims that are supported by the provided research.

            Research findings:

            {research_findings}
            """
    )

    return {
        "analysis": response.model_dump(),
        "analysis_required": False,
    }

    #give to llm with structure and a prompt