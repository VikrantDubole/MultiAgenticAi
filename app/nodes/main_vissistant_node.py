from app.agents.vissistant_agent import VissistantAgent

vissistant_agent = VissistantAgent()


def main_vissistant_node(state: dict) -> dict:

    question = state["question"]

    # Discover all registered documents and videos.
    selected_collections = state.get("collection_names", [])

    print("\n========== MULTI-SOURCE VISSISTANT RETRIEVAL ==========")
    print("Question:", question)
   # print("Registered sources:", len(sources))
    print("Selected collections:", len(selected_collections))

    all_evidence = []

    # Retrieve from every registered collection.
    for collection_name in selected_collections:

        

        #print(f"\nSearching: {source.get('filename') or source.get('title')}")
        print("Collection:", collection_name)

        result = vissistant_agent.retrieve(
            question=question,
            collection_name=collection_name,
            chat_history=state.get("chat_history", []),
            retriever_strategy=state.get("retriever_strategy")
        )

        documents = result.get("documents", [])

        for doc in documents:
            metadata = doc.setdefault("metadata", {})
            metadata["collection_name"] = collection_name
           # metadata["registered_source_type"] = source.get("type", "document")
            #metadata["registered_source_name"] = (
            #    source.get("filename") or source.get("title")
            #)

        all_evidence.extend(documents)

        print("Retrieved:", len(documents))

    print("\nTotal evidence retrieved:", len(all_evidence))
    print("=======================================================\n")

    return {
        "transcript_evidence": all_evidence
    }