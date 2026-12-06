
from app.agents.vissistant_agent import VissistantAgent

vissistant_agent = VissistantAgent()


def main_vissistant_node(state: dict) -> dict:
    result = vissistant_agent.retrieve(
        question=state["question"],
        collection_name=state["collection_name"],
        chat_history=state.get("chat_history", [])
    )
    print("\n========== RAW VISSISTANT RETRIEVAL ==========")

    print("Collection:", state["collection_name"])
    print("Question:", state["question"])

    for index, doc in enumerate(result.get("documents", []), start=1):
        print(f"\n--- Document {index} ---")
        print(doc)

    print("==============================================\n")

    documents = result.get("documents", [])

    print("\nRetrieved document count:", len(documents))

    if not documents:
        print("WARNING: Vissistant returned no evidence!")

    return {
        #"transcript_evidence": result.get("documents", [])
        "transcript_evidence": documents
    }
