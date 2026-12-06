
from app.state import State
from app.llm.groq import get_llm
from app.schemas.analyst_schema import AnalysisResult



async def analyst(state: State) -> dict:
    llm = get_llm()

    analyst_llm = llm.with_structured_output(
        AnalysisResult,
        method="json_mode"
    )

    transcript_evidence = state.get("transcript_evidence", [])
    research_findings = state.get("research_findings", [])

    if not transcript_evidence and not research_findings:
        return {"analysis": {}, "analysis_required": True}

    question = state.get("question") or state.get("topic", "")

    # Limit transcript evidence.
    if isinstance(transcript_evidence, list):
        transcript_evidence = transcript_evidence[:4]
    else:
        transcript_evidence = str(transcript_evidence)[:4000]

    # Limit external research.
    if isinstance(research_findings, list):
        research_findings = research_findings[:4]
    else:
        research_findings = str(research_findings)[:4000]

    response = await analyst_llm.ainvoke(
        [
            ("system", """
                You are an expert evidence analyst in an Agentic RAG system.

                Analyze transcript evidence and external research
                to answer the user's question.

                Responsibilities:
                1. Extract important factual findings.
                2. Identify supporting sources.
                3. Identify agreements and contradictions.
                4. Distinguish facts from interpretations.
                5. Identify missing evidence.

                Rules:
                - Never invent facts, citations, or sources.
                - Use only supplied evidence.
                - Preserve source metadata.
                - Do not write the final answer.
                - Keep findings concise.
                - Limit each category to a maximum of 3 entries.
                - Transcript evidence is already ranked by a fine-tuned Cross-Encoder.
                - Treat earlier transcript chunks as more relevant than later chunks.
                - Preserve video timestamps and source references when reporting findings.
                - Clearly distinguish transcript evidence from external research.
                - Do not treat retrieval ranking as proof of factual correctness.

                Return your analysis in valid JSON format.

                Required fields:
                key_findings, insights, trends,
                contradictions, recommendations.
            """),
            ("human", f"""
                USER QUESTION:
                {question[:500]}

                TRANSCRIPT EVIDENCE:
                {transcript_evidence}

                EXTERNAL RESEARCH:
                {research_findings}
            """)
        ]
    )

    return {
        "analysis": response.model_dump(),
        "analysis_required": False
    }
