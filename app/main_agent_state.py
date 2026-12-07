
from typing import TypedDict, Literal, Optional


class MainAgentState(TypedDict, total=False):
    # User input
    question: str
    collection_names: list[str]
    chat_history: list
    retriever_strategy: str | None
    # Operation
    operation: Literal["ingest", "query"]
    source_type: Literal["url", "file", "document"]
    source: str
    file_path: str
    language: str

    # Routing
    route: Literal["vissistant", "multiagenticai", "both"]

    # Ingestion result
    ingestion_result: dict

    # Agent results
    transcript_evidence: list[dict]
    research_findings: list

    # Final response
    final_answer: str
