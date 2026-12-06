
from langgraph.graph import StateGraph, START, END

from app.main_agent_state import MainAgentState
from app.agents.main_supervisor_agent import main_supervisor
from app.nodes.main_vissistant_node import main_vissistant_node
from app.nodes.multiagenticai_node import multiagenticai_node
from app.nodes.vissistant_ingestion_node import vissistant_ingestion_node


def route_after_main_supervisor(state: MainAgentState):
    # Explicit ingestion requests bypass LLM routing.
    if state.get("operation") == "ingest":
        return "ingest"

    route = state["route"]

    if route == "vissistant":
        return "vissistant"

    if route == "multiagenticai":
        return "multiagenticai"

    if route == "both":
        return "vissistant"

    return END


main_graph = StateGraph(MainAgentState)

main_graph.add_node("main_supervisor", main_supervisor)
main_graph.add_node("ingest", vissistant_ingestion_node)
main_graph.add_node("vissistant", main_vissistant_node)
main_graph.add_node("multiagenticai", multiagenticai_node)

main_graph.add_edge(START, "main_supervisor")

main_graph.add_conditional_edges(
    "main_supervisor",
    route_after_main_supervisor,
    {
        "ingest": "ingest",
        "vissistant": "vissistant",
        "multiagenticai": "multiagenticai",
        END: END,
    }
)

main_graph.add_edge("ingest", END)


def route_after_vissistant(state: MainAgentState):
    return "multiagenticai"


main_graph.add_conditional_edges(
    "vissistant",
    route_after_vissistant,
    {
        "multiagenticai": "multiagenticai",
        END: END,
    }
)

main_graph.add_edge("multiagenticai", END)

main_graph = main_graph.compile()
