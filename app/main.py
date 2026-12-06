
from app.main_graph import main_graph
import asyncio
from pathlib import Path


async def main():
    print("\n========== AGENTIC RAG SYSTEM ==========")
    print("1. Ingest YouTube URL")
    print("2. Upload audio/video file")
    print("3. Ask a question")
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
        question = input("\nEnter your question: ").strip()

        if not question:
            print("Question cannot be empty.")
            return

        collection_name = input(
            "Enter transcript collection name: "
        ).strip()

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
