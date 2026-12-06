from langgraph.graph import StateGraph, START, END
from app.state import State
from app.agents.reflection_agent import reflection_node
from app.agents.reviewer_agent import reviewer_node, route_after_review
from app.agents.writer_agent import writer_node
from app.agents.writer_agent_small import writer_node_small
from app.agents.supervisor_agent import supervisor, route_from_supervisor
from app.agents.analyst_agent import analyst
from app.agents.research_agent import research_agent
from typing import Literal

#Graph

graph = StateGraph(State)

graph.add_node("supervisor", supervisor)
#graph.add_node("writer",writer_node)
graph.add_node("writer",writer_node_small)
graph.add_node("research", research_agent)
graph.add_node("analyst", analyst)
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
graph.add_edge("research", "supervisor")
graph.add_edge("analyst","writer")
graph.add_edge("writer","reviewer")

graph.add_conditional_edges(
    "reviewer", route_after_review,
      {#router 
        "reflection": "reflection",
         END: END,
    }
)
graph.add_edge("reflection", "supervisor")

graph_structure = graph.compile()