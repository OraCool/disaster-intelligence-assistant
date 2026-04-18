"""End-to-end test for the LangGraph supervisor + workers.

We mock at two seams:
  1. The supervisor's LLM (returns a routing decision via structured output).
  2. The two specialist nodes (replace MCP-calling worker functions with
     async stubs that return canned results).

This proves the graph topology is correct — single, dual, and 'end' routing
each produce the expected merged output — without needing live MCP servers
or LLM API keys.
"""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from agents import disaster_agent, graph as graph_module, rag_agent, supervisor


class _FakeRouter:
    """Mimics .with_structured_output(_Route).ainvoke → _Route."""

    def __init__(self, destination: str):
        self.destination = destination

    async def ainvoke(self, _messages):
        from agents.supervisor import _Route  # noqa: PLC0415

        return _Route(destination=self.destination, reason="test")


class _FakeLLM:
    def __init__(self, destination: str):
        self.destination = destination

    def with_structured_output(self, _schema):
        return _FakeRouter(self.destination)


async def _fake_rag_node(state):
    return {
        "rag_result": "Floods kill via drowning [1].",
        "rag_citations": [{"id": 1, "source": "doc_flood.md", "snippet": "Floods..."}],
    }


async def _fake_disaster_node(state):
    return {"disaster_result": "Bangladesh suffered 5 floods between 2000 and 2020."}


def _patch_workers(monkeypatch):
    """Replace worker nodes inside the COMPILED graph as well as their modules."""
    monkeypatch.setattr(rag_agent, "rag_node", _fake_rag_node)
    monkeypatch.setattr(disaster_agent, "disaster_node", _fake_disaster_node)
    # The graph holds direct references to the original functions, so we need
    # to rebuild it after patching.
    new_graph = graph_module.build_graph()
    monkeypatch.setattr(graph_module, "app_graph", new_graph)
    return new_graph


@pytest.mark.parametrize(
    "destination,expects",
    [
        ("rag", ["**Knowledge**", "Floods kill"]),
        ("disaster", ["**Statistics**", "Bangladesh"]),
        ("both", ["**Knowledge**", "**Statistics**", "Floods kill", "Bangladesh"]),
    ],
)
async def test_routing_dispatches_correct_workers(monkeypatch, destination, expects):
    monkeypatch.setattr(supervisor, "get_llm", lambda: _FakeLLM(destination))
    monkeypatch.setattr(rag_agent, "rag_node", _fake_rag_node)
    monkeypatch.setattr(disaster_agent, "disaster_node", _fake_disaster_node)

    # Rebuild the graph *with the patched node functions wired in*. Because
    # supervisor.get_llm is called dynamically at node-execution time, the
    # patch above also takes effect for the supervisor.
    from agents.disaster_agent import disaster_node as patched_disaster
    from agents.rag_agent import rag_node as patched_rag
    from agents.state import AppState
    from langgraph.graph import END, START, StateGraph

    g = StateGraph(AppState)
    g.add_node("supervisor", supervisor.supervisor_node)
    g.add_node("rag", patched_rag)
    g.add_node("disaster", patched_disaster)
    g.add_node("merge", graph_module.merge_node)
    g.add_edge(START, "supervisor")
    g.add_conditional_edges(
        "supervisor", graph_module._route, ["rag", "disaster", "merge"]
    )
    g.add_edge("rag", "merge")
    g.add_edge("disaster", "merge")
    g.add_edge("merge", END)
    compiled = g.compile()

    state = {
        "messages": [HumanMessage(content="test query")],
        "rag_result": None,
        "rag_citations": None,
        "disaster_result": None,
        "next": "",
    }
    final = await compiled.ainvoke(state)
    last = final["messages"][-1]
    assert isinstance(last, AIMessage)
    for needle in expects:
        assert needle in last.content


async def test_end_route_returns_help_message(monkeypatch):
    monkeypatch.setattr(supervisor, "get_llm", lambda: _FakeLLM("end"))
    state = {
        "messages": [HumanMessage(content="hi there")],
        "rag_result": None,
        "rag_citations": None,
        "disaster_result": None,
        "next": "",
    }
    final = await graph_module.app_graph.ainvoke(state)
    last = final["messages"][-1]
    assert "Knowledge" in last.content and "Statistics" in last.content


async def test_merge_node_handles_only_rag():
    state = {
        "messages": [],
        "rag_result": "Just knowledge",
        "rag_citations": [],
        "disaster_result": None,
        "next": "rag",
    }
    out = await graph_module.merge_node(state)
    msg = out["messages"][0]
    assert "**Knowledge**" in msg.content
    assert "**Statistics**" not in msg.content


async def test_merge_node_handles_only_disaster():
    state = {
        "messages": [],
        "rag_result": None,
        "rag_citations": None,
        "disaster_result": "Just numbers",
        "next": "disaster",
    }
    out = await graph_module.merge_node(state)
    msg = out["messages"][0]
    assert "**Statistics**" in msg.content
    assert "Just numbers" in msg.content


def test_route_function_returns_lists():
    """_route must always return a list so add_conditional_edges fans out cleanly."""
    assert graph_module._route({"next": "rag"}) == ["rag"]
    assert graph_module._route({"next": "disaster"}) == ["disaster"]
    assert graph_module._route({"next": "both"}) == ["rag", "disaster"]
    assert graph_module._route({"next": "end"}) == ["merge"]
    assert graph_module._route({"next": "unknown_value"}) == ["merge"]


def test_extract_citations_handles_garbage():
    """Citation extraction must not raise on malformed tool messages."""
    from agents.rag_agent import _extract_citations
    from langchain_core.messages import ToolMessage

    msgs = [
        ToolMessage(
            content="not json", tool_call_id="x", name="search_disaster_knowledge"
        ),
        ToolMessage(
            content='{"answer":"x","citations":[{"id":1,"source":"a.md"}]}',
            tool_call_id="y",
            name="search_disaster_knowledge",
        ),
    ]
    cites = _extract_citations(msgs)
    assert cites == [{"id": 1, "source": "a.md"}]
