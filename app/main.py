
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
        question = input("\nEnter your question: ").strip()

        if not question:
            print("Question cannot be empty.")
            return

        print("\nAvailable document collections:")

        try:
            documents_result = vissistant_agent.list_documents()
            documents = documents_result.get("documents", [])

            if documents:
                for index, document in enumerate(documents, start=1):
                    print(
                        f"{index}. {document['filename']} "
                        f"({document['collection_name']})"
                    )
            else:
                print("No uploaded document collections found.")

        except Exception as exc:
            print(f"Could not retrieve document list: {exc}")

        collection_name = input(
            "\nEnter collection name to search: "
        ).strip()

        if not collection_name:
            print("Collection name cannot be empty.")
            return

        initial_state.update({
            "question": question,
            "operation": "query",
            "collection_name": collection_name,
        })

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

        if final_state.get("collection_name"):
            print("\nCOLLECTION NAME:")
            print(final_state["collection_name"])

    except Exception as exc:
        print(f"\nWorkflow failed: {exc}")
        raise


if __name__ == "__main__":
    asyncio.run(main())
