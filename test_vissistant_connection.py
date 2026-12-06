
from app.agents.vissistant_agent import VissistantAgent

agent = VissistantAgent()

result = agent.retrieve(
    question="What are the main topics discussed?",
    collection_name="YOUR_EXISTING_COLLECTION",
    chat_history=[]
)

print("Rewritten query:", result["rewritten_query"])
print("\nRetrieved documents:")

for doc in result["documents"]:
    print("\nContent:", doc["content"][:300])
    print("Metadata:", doc["metadata"])
