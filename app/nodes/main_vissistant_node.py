
from app.agents.vissistant_agent import VissistantAgent

vissistant_agent = VissistantAgent()


def main_vissistant_node(state: dict) -> dict:
    result = vissistant_agent.retrieve(
        question=state["question"],
        collection_name=state["collection_name"],
        chat_history=state.get("chat_history", [])
    )

    return {
        "transcript_evidence": result.get("documents", [])
    }
