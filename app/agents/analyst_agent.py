from app.state import State
from app.llm.groq import get_llm
from app.schemas.analyst_schema import AnalysisResult

async def analyst(state:State)->dict:

    llm = get_llm()
    analyst_llm = llm.with_structured_output(AnalysisResult, method="json_mode",)

    research_findings = state.get("research_findings",[])

    if not research_findings:
        return {
            state["analysis"]: [],
            state["analysis_required"]:"False"
        } 

    response = await analyst_llm.ainvoke(
        [
            (
                'system',""" You are an expert research analyst.
                
                            Analyze the research findings below.
                
                            Your job is to:
                
                            1. Identify the most important factual findings.
                            2. Interpret what those findings mean.
                            3. Identify meaningful trends.
                            4. Identify contradictions between sources.
                            5. Provide useful recommendations for creating a high-quality LinkedIn post.
                
                            Do NOT invent facts.
                
                            Only make claims that are supported by the provided research.
                             The JSON object must contain these fields:
                            - key_findings: list of important factual findings
                            - insights: list of interpretations supported by the findings
                            - trends: list of meaningful trends
                            - contradictions: list of disagreements between sources
                            - recommendations: list of recommendations for the writer
                            
                            Requirements:
                            - Return JSON only
                            - Use only evidence supported by the research.
                            - Separate factual findings from your interpretations.
                            - Identify trends supported by multiple findings where possible.
                            - Include contradictions only when sources genuinely disagree.
                            - Do not invent facts or sources.
                            - Return the requested structured output, not a Markdown table

                            Do not return Markdown, code fences, or a table."""
            ),
            (
              'human',
              f"Topic: {state['topic']}\n\n"
              f"Research findings: {state.get('research_findings', [])}" 
            )
        ]
    )
    
    

    return {
        "analysis": response.model_dump(),
        "analysis_required": False,
    }

















"""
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