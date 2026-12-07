
import os
import requests


class VissistantAgent:
    def __init__(self):
        self.base_url = os.getenv(
            "VISSISTANT_API_URL",
            "http://127.0.0.1:8001"
        )

    def ingest_url(
        self,
        source: str,
        language: str = "english"
    ):
        response = requests.post(
            f"{self.base_url}/ingest/url",
            json={
                "source": source,
                "language": language
            },
            timeout=600
        )

        response.raise_for_status()
        return response.json()

    def ingest_file(
        self,
        file_path: str,
        language: str = "english"
    ):
        with open(file_path, "rb") as file:
            response = requests.post(
                f"{self.base_url}/ingest/upload",
                files={
                    "file": (
                        os.path.basename(file_path),
                        file
                    )
                },
                data={"language": language},
                timeout=600
            )

        response.raise_for_status()
        return response.json()

    
    def ingest_document(self, file_path: str):
        with open(file_path, "rb") as file:
            response = requests.post(
                f"{self.base_url}/ingest/document",
                files={
                    "file": (
                        os.path.basename(file_path),
                        file
                    )
                },
                timeout=600
            )

        response.raise_for_status()
        return response.json()

    def list_documents(self):
        response = requests.get(
            f"{self.base_url}/documents",
            timeout=30
        )

        response.raise_for_status()
        return response.json()


    def retrieve(
        self,
        question: str,
        collection_name: str,
        chat_history: list = None,
        retriever_strategy: str = None
    ):
        response = requests.post(
            f"{self.base_url}/retrieve",
            json={
                "question": question,
                "collection_name": collection_name,
                "chat_history": chat_history or [],
                "retriever_strategy": retriever_strategy
            },
            timeout=120
        )

        if not response.ok:
            print("\n========== VISSISTANT API ERROR ==========")
            print("Status:", response.status_code)
            print("Response:", response.text)
            print("==========================================\n")
        response.raise_for_status()
        return response.json()
