
from app.main_graph import main_graph
from app.agents.vissistant_agent import VissistantAgent
import asyncio
from pathlib import Path



vissistant_agent = VissistantAgent()


async def main():
    print("\n========== AGENTIC RAG SYSTEM ==========")
    print("1. Ingest YouTube URL")
    print("2. Upload audio/video file")
    print("3. Upload document (PDF/DOCX/TXT)")
    print("4. Ask a question")
    print("========================================")

    choice = input("\nChoose an operation: ").strip()

    initial_state = {
        "chat_history": [],
        "transcript_evidence": [],
        "research_findings": [],
        "final_answer": "",
    }

    if choice == "1":
        source = input("\nEnter YouTube URL: ").strip()

        if not source:
            print("URL cannot be empty.")
            return

        initial_state.update({
            "question": f"Ingest this YouTube video: {source}",
            "operation": "ingest",
            "source_type": "url",
            "source": source,
            "language": "english",
        })

    elif choice == "2":
        file_path = input("\nEnter audio/video file path: ").strip()
        file_path = Path(file_path.strip('"')).expanduser()

        if not file_path.is_file():
            print("File does not exist.")
            return

        initial_state.update({
            "question": f"Ingest this uploaded file: {file_path.name}",
            "operation": "ingest",
            "source_type": "file",
            "file_path": str(file_path),
            "language": "english",
        })

    elif choice == "3":
        file_path = input("\nEnter document path (PDF/DOCX/TXT): ").strip()
        file_path = Path(file_path.strip('"')).expanduser()

        if not file_path.is_file():
            print("File does not exist.")
            return

        if file_path.suffix.lower() not in [".pdf", ".docx", ".txt"]:
            print("Unsupported document format.")
            return

        initial_state.update({
            "question": f"Ingest this document: {file_path.name}",
            "operation": "ingest",
            "source_type": "document",
            "file_path": str(file_path),
        })

    
    elif choice == "4":
        try:
            documents_result = vissistant_agent.list_documents()
            documents = documents_result.get("documents", [])

            if not documents:
                print("\nNo registered sources found.")
                return

            print("\n========== AVAILABLE SOURCES ==========")
            print("0. Search ALL collections")

            for index, source in enumerate(documents, start=1):
                source_name = (
                    source.get("filename")
                    or source.get("title")
                    or "Unknown source"
                )

                source_type = source.get("type", "document")

                print(
                    f"{index}. [{source_type.upper()}] "
                    f"{source_name}"
                )

            print("=======================================")

            selection = input(
                "\nChoose a collection (0 for all): "
            ).strip()

            if not selection.isdigit():
                print("Invalid selection.")
                return

            selection = int(selection)

            if selection < 0 or selection > len(documents):
                print("Invalid collection number.")
                return

            question = input("\nEnter your question: ").strip()

            if not question:
                print("Question cannot be empty.")
                return

            print("\n========== RETRIEVAL EXPERIMENT ==========")
            print("1. Experiment A - Dense RAG")
            print("2. Experiment B - Dense + Fine-Tuned Cross-Encoder")
            print("3. Experiment C - Hybrid + Fine-Tuned Cross-Encoder")
            print("==========================================")

            strategy_choice = input("\nChoose an experiment (1-3): ").strip()

            strategies = {
                "1": "vector",
                "2": "vector_cross_encoder",
                "3": "hybrid_cross_encoder",
            }

            if strategy_choice not in strategies:
                print("Invalid experiment selection.")
                return

            retriever_strategy = strategies[strategy_choice]

            if selection == 0:
                collection_names = [
                    source["collection_name"]
                    for source in documents
                ]
            else:
                collection_names = [
                    documents[selection - 1]["collection_name"]
                ]

            initial_state.update({
                "question": question,
                "operation": "query",
                "route": "vissistant",
                "collection_names": collection_names,
                "retriever_strategy": retriever_strategy,
            })

            print(
                f"\nSearching {len(collection_names)} collection(s)..."
            )

        except Exception as exc:
            print(f"Could not retrieve sources: {exc}")
            return


    else:
        print("Invalid choice.")
        return

    print("\nStarting Agentic RAG workflow...\n")

    try:
        final_state = await main_graph.ainvoke(
            initial_state,
            config={"recursion_limit": 50},
        )

        print("\n" + "=" * 50)
        print("WORKFLOW FINISHED")
        print("=" * 50)

        print("\nFINAL ANSWER:\n")
        print(final_state.get("final_answer", "No answer generated."))

        if final_state.get("collection_names"):
            print("\nSEARCHED COLLECTIONS:")
            for collection in final_state["collection_names"]:
                print(f"- {collection}")

    except Exception as exc:
        print(f"\nWorkflow failed: {exc}")
        raise


if __name__ == "__main__":
    asyncio.run(main())
