
import json

from app.state import State
from app.llm.groq import get_llm
from app.schemas.analyst_schema import AnalysisResult


def prepare_evidence(items, limit=4, max_chars=1500):
    """Keep relevant evidence text and citation metadata."""

    if not isinstance(items, list):
        items = [items] if items else []

    prepared = []

    for item in items[:limit]:
        if isinstance(item, dict):
            data = item
            metadata = item.get("metadata", {}) or {}
            content = (
                item.get("page_content")
                or item.get("content")
                or item.get("text")
                or item.get("snippet")
                or item.get("summary")
            )

        elif hasattr(item, "page_content"):
            data = {}
            metadata = getattr(item, "metadata", {}) or {}
            content = item.page_content

        else:
            data = {}
            metadata = {}
            content = str(item)

        evidence = {}

        # Preserve useful source and citation metadata.
        fields = [
            "type",
            "title",
            "video_title",
            "source",
            "source_type",
            "content_type",
            "filename",
            "url",
            "video_url",
            "page",
            "video_id",
            "chunk_id",
            "start_time",
            "end_time",
            "duration",
            "uploader",
        ]

        for field in fields:
            value = metadata.get(field, data.get(field))
            if value is not None:
                evidence[field] = value

        # Keep the actual retrieved content.
        if content:
            evidence["content"] = str(content)[:max_chars]
        elif data:
            evidence["content"] = json.dumps(
                data,
                default=str
            )[:max_chars]

        prepared.append(evidence)

    return prepared


async def analyst(state: State) -> dict:
    llm = get_llm()

    analyst_llm = llm.with_structured_output(
        AnalysisResult,
        method="json_mode"
    )

    transcript_evidence = prepare_evidence(
        state.get("transcript_evidence", [])
    )

    research_findings = prepare_evidence(
        state.get("research_findings", [])
    )

    if not transcript_evidence and not research_findings:
        return {"analysis": {}, "analysis_required": True}

    question = state.get("question") or state.get("topic", "")

    response = await analyst_llm.ainvoke(
        [
            ("system", """
You are an expert evidence analyst in an Agentic RAG system.

Analyze transcript evidence, document evidence and external research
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
- Preserve source metadata, including document pages
  and video timestamps.
- Do not write the final answer.
- Keep findings concise.
- Limit each category to a maximum of 3 entries.
- Transcript evidence is already ranked by a fine-tuned Cross-Encoder.
- Evidence is provided in retrieval-ranking order.
- Evaluate relevance using the actual document content.
- Connect facts across multiple documents when answering multi-hop questions.
- Do not discard evidence merely because an individual document does not contain the complete answer.
- Clearly distinguish transcript evidence from external research.
- Do not treat retrieval ranking as proof of factual correctness.

Return valid JSON with:
key_findings, insights, trends,
contradictions, recommendations.
"""),
            ("human", f"""
USER QUESTION:
{question[:500]}

TRANSCRIPT EVIDENCE:
{json.dumps(transcript_evidence, ensure_ascii=False)}

EXTERNAL RESEARCH:
{json.dumps(research_findings, ensure_ascii=False)}
""")
        ]
    )

    return {
        "analysis": response.model_dump(),
        "analysis_required": False
    }
