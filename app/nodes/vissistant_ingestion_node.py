
from app.agents.vissistant_agent import VissistantAgent


vissistant_agent = VissistantAgent()


def vissistant_ingestion_node(state: dict) -> dict:
    source_type = state["source_type"]
    language = state.get("language", "english")

    if source_type == "url":
        result = vissistant_agent.ingest_url(
            source=state["source"],
            language=language
        )

    elif source_type == "file":
        result = vissistant_agent.ingest_file(
            file_path=state["file_path"],
            language=language
        )

    else:
        raise ValueError(f"Unsupported source type: {source_type}")

    return {
        "ingestion_result": result,
        "collection_name": result["collection_name"],
        "final_answer": (
            f"Content successfully ingested.\n"
            f"Title: {result['title']}\n"
            f"Collection: {result['collection_name']}\n"
            f"Summary: {result['summary']}"
        )
    }
