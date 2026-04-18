"""LangGraph wiring for the Disaster Intelligence Assistant.

Topology (mirrors module_3.4_mcp's parallel-fanout pattern):

  START → supervisor ──→ rag         ──→ merge → END
                     ──→ disaster    ──→
                     ──→ rag + disaster (parallel) ──→
                     ──→ merge directly (when next='end')
"""

from __future__ import annotations

from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph

from .disaster_agent import disaster_node
from .rag_agent import rag_node
from .state import AppState
from .supervisor import supervisor_node


def _route(state: AppState) -> list[str]:
    dest = state.get("next", "end")
    if dest == "rag":
        return ["rag"]
    if dest == "disaster":
        return ["disaster"]
    if dest == "both":
        return ["rag", "disaster"]
    return ["merge"]


async def merge_node(state: AppState) -> dict:
    """Combine rag_result and disaster_result into a single AIMessage."""
    parts: list[str] = []

    if state.get("rag_result"):
        parts.append(f"**Knowledge**\n\n{state['rag_result']}")

    if state.get("disaster_result"):
        parts.append(f"**Statistics**\n\n{state['disaster_result']}")

    if not parts:
        content = (
            "I can answer two kinds of disaster questions:\n"
            "  • Knowledge — *Why are tsunamis deadly?* / *How do levees work?*\n"
            "  • Statistics — *Top 10 deadliest earthquakes*, *Floods in Bangladesh since 2000*\n"
            "Or ask both at once: *Why are tropical cyclones deadly, and which countries had the most cyclone deaths?*"
        )
    else:
        content = "\n\n---\n\n".join(parts)

    return {"messages": [AIMessage(content=content)]}


def build_graph():
    graph = StateGraph(AppState)

    graph.add_node("supervisor", supervisor_node)
    graph.add_node("rag", rag_node)
    graph.add_node("disaster", disaster_node)
    graph.add_node("merge", merge_node)

    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges("supervisor", _route, ["rag", "disaster", "merge"])
    graph.add_edge("rag", "merge")
    graph.add_edge("disaster", "merge")
    graph.add_edge("merge", END)

    return graph.compile()


# Module-level compiled graph — import from app.py
app_graph = build_graph()
