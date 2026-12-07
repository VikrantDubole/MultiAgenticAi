import asyncio
import time
import re
import string
from collections import Counter

import pandas as pd
from datasets import load_dataset
import os
from app.main_graph import main_graph


# Load the same 100 HotpotQA validation examples.
dataset = load_dataset(
    "hotpotqa/hotpot_qa",
    "distractor",
    split="validation[:100]"
)

print(f"Loaded {len(dataset)} HotpotQA questions.")


def normalize_answer(text: str) -> str:
    """Normalize answers using HotpotQA evaluation conventions."""
    text = text.lower()
    text = "".join(
        char for char in text
        if char not in string.punctuation
    )
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def calculate_exact_match(prediction: str, expected: str) -> float:
    return float(
        normalize_answer(prediction) == normalize_answer(expected)
    )


def calculate_f1(prediction: str, expected: str) -> float:
    predicted_tokens = normalize_answer(prediction).split()
    expected_tokens = normalize_answer(expected).split()

    if not predicted_tokens or not expected_tokens:
        return float(predicted_tokens == expected_tokens)

    common = Counter(predicted_tokens) & Counter(expected_tokens)
    overlap = sum(common.values())

    if overlap == 0:
        return 0.0

    precision = overlap / len(predicted_tokens)
    recall = overlap / len(expected_tokens)

    return 2 * precision * recall / (precision + recall)


def calculate_supporting_title_recall(
    retrieved_documents: list,
    supporting_facts: dict
) -> float:
    """Measure whether retrieved documents contain supporting titles."""

    expected_titles = {
        normalize_answer(title)
        for title in supporting_facts.get("title", [])
    }

    retrieved_titles = {
        normalize_answer(
            doc.get("metadata", {}).get("title", "")
        )
        for doc in retrieved_documents
    }

    if not expected_titles:
        return 0.0

    matched_titles = expected_titles & retrieved_titles

    return len(matched_titles) / len(expected_titles)




# Existing Vissistant collection containing 100 HotpotQA questions.
COLLECTION_NAME = "hotpotqa_100"

# Start with a very small test.
MAX_SAMPLES = 3

# Run one strategy at a time.
EXPERIMENTS = {
    "A_Dense": "vector",
    "B_Dense_CrossEncoder": "vector_cross_encoder",
    "C_Hybrid_CrossEncoder": "hybrid_cross_encoder",
}

# Checkpoint file.
RESULTS_FILE = "hotpotqa_agentic_results_v2.csv"


def save_checkpoint(results: list):
    """Save completed evaluation records immediately."""
    if not results:
        return

    new_results = pd.DataFrame(results)

    if os.path.exists(RESULTS_FILE):
        existing_results = pd.read_csv(RESULTS_FILE)

        combined = pd.concat(
            [existing_results, new_results],
            ignore_index=True
        )

        combined = combined.drop_duplicates(
            subset=["experiment", "question_id"],
            keep="last"
        )
    else:
        combined = new_results

    combined.to_csv(RESULTS_FILE, index=False)
    print(f"Checkpoint saved: {len(combined)} records")


async def evaluate_question(sample, experiment_name, strategy):
    question = sample["question"]

    initial_state = {
        "question": question,
        "collection_names": [COLLECTION_NAME],
        "chat_history": [],
        "retriever_strategy": strategy,
        "operation": "query",
        "evaluation_mode": True,
    }

    start_time = time.time()

    # Execute your existing MultiAgenticAi workflow.
    result = await main_graph.ainvoke(initial_state)

    latency = time.time() - start_time

    predicted_answer = result.get("final_answer", "")

    retrieved_documents = result.get(
        "transcript_evidence", []
    )

    expected_answer = sample["answer"]

    supporting_facts = sample["supporting_facts"]

    metrics = {
        "question_id": sample["id"],
        "experiment": experiment_name,
        "strategy": strategy,
        "question": question,
        "expected_answer": expected_answer,
        "predicted_answer": predicted_answer,
        "exact_match": calculate_exact_match(
            predicted_answer,
            expected_answer
        ),
        "f1": calculate_f1(
            predicted_answer,
            expected_answer
        ),
        "supporting_title_recall": calculate_supporting_title_recall(
            retrieved_documents,
            supporting_facts
        ),
        "latency_seconds": round(latency, 2),
        "retrieved_titles": [
            doc.get("metadata", {}).get("title", "")
            for doc in retrieved_documents
        ],
    }

    return metrics


# Conservative Groq TPM protection.
REQUEST_DELAY_SECONDS = 65
MAX_RETRIES = 3


async def run_evaluation():

    # Load existing checkpoints for resume support.
    if os.path.exists(RESULTS_FILE):
        existing = pd.read_csv(RESULTS_FILE)

        completed = {
            (str(row["experiment"]), str(row["question_id"]))
            for _, row in existing.iterrows()
        }

        print(f"Resuming: {len(completed)} evaluations already completed.")
    else:
        completed = set()

    for experiment_name, strategy in EXPERIMENTS.items():

        print(f"\n========== {experiment_name} ==========")

        for sample in dataset.select(range(MAX_SAMPLES)):

            question_id = str(sample["id"])
            checkpoint_key = (experiment_name, question_id)

            if checkpoint_key in completed:
                print(f"Skipping completed question: {question_id}")
                continue

            print(f"\nEvaluating question: {question_id}")
            print("Strategy:", strategy)

            for attempt in range(MAX_RETRIES + 1):

                try:
                    metrics = await evaluate_question(
                        sample,
                        experiment_name,
                        strategy
                    )

                    save_checkpoint([metrics])
                    completed.add(checkpoint_key)

                    print(
                        f"EM: {metrics['exact_match']} | "
                        f"F1: {metrics['f1']:.3f} | "
                        f"Supporting recall: "
                        f"{metrics['supporting_title_recall']:.3f} | "
                        f"Latency: {metrics['latency_seconds']}s"
                    )

                    break

                except Exception as error:

                    error_message = str(error).lower()

                    is_rate_limit = any(
                        term in error_message
                        for term in [
                            "429",
                            "rate_limit",
                            "rate limit",
                            "tokens per minute",
                            "tpm",
                        ]
                    )

                    if not is_rate_limit or attempt == MAX_RETRIES:
                        raise

                    wait_seconds = REQUEST_DELAY_SECONDS * (2 ** attempt)

                    print(
                        f"Possible Groq rate limit. "
                        f"Retrying in {wait_seconds} seconds..."
                    )

                    await asyncio.sleep(wait_seconds)

            # Allow the TPM window to recover between questions.
            await asyncio.sleep(REQUEST_DELAY_SECONDS)

    print("\nEvaluation completed.")


if __name__ == "__main__":
    asyncio.run(run_evaluation())