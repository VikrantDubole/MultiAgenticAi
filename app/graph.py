from langgraph.graph import StateGraph, START, END
from app.state import State
from app.nodes.reflection_agent import reflection_node
from app.nodes.reviewer_agent import reviewer_node, route_after_review
from app.nodes.writer_agent import writer_node
from app.nodes.supervisor_agent import supervisor, route_from_supervisor
from typing import Literal

#Graph

graph = StateGraph(State)

graph.add_node("supervisor", supervisor)
graph.add_node("writer",writer_node)
graph.add_node("research", research_agent)
graph.add_node("analyst", analyst_agent)
# graph.add_node("tools",tool_node)
# graph.add_node("extract_draft",extract_draft_node)
graph.add_node("reviewer",reviewer_node)
graph.add_node("reflection",reflection_node)


graph.add_edge(START,"supervisor")

graph.add_conditional_edges(
    "supervisor", 
      route_from_supervisor,
   {
        "research": "research",
        "analyst": "analyst",
        "writer": "writer",
        "end": END,
    }
)
graph.add_edge("research","analyst")
graph.add_edge("analyst","writer")
graph.add_edge("writer","reviewer")

graph.add_conditional_edges(
    "reviewer", route_after_review
)
graph.add_edge("reflection", "supervisor")

app = graph.compile()