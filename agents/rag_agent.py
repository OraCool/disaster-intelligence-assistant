"""RAG specialist — calls the RAG MCP server's search_disaster_knowledge tool.

The system prompt instructs the agent to preserve the ``[n]`` citation markers
returned by the tool so the UI can render attribution. The tool result also
includes structured citation metadata which we extract back into the graph state.
"""

from __future__ import annotations

import json

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient

from config import RAG_MCP, get_agent_llm

from .state import AppState

_SYSTEM = SystemMessage(
    content="""You are a disaster knowledge assistant.

You have one tool: `search_disaster_knowledge(query, k=5)`.
- For any qualitative or explanatory question about disasters, call this tool ONCE
  with a focused query string and use its `answer` directly.
- The tool's `answer` already contains inline citation markers like [1], [2].
  Preserve those markers verbatim in your final response — do NOT re-number,
  remove, or rewrite them.
- If the tool returns an empty answer or an error, say so clearly. Do not invent
  facts to fill the gap."""
)


def _extract_citations(tool_messages: list[ToolMessage]) -> list[dict]:
    """Pull the most recent tool result and return its citations list (or [])."""
    for msg in reversed(tool_messages):
        if msg.name != "search_disaster_knowledge":
            continue
        try:
            payload = (
                json.loads(msg.content) if isinstance(msg.content, str) else msg.content
            )
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(payload, dict) and isinstance(payload.get("citations"), list):
            return payload["citations"]
    return []


async def rag_node(state: AppState) -> dict:
    """Run the RAG worker and return its answer + extracted citations."""
    last_human = next(
        (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        None,
    )
    if last_human is None:
        return {"rag_result": "No question provided.", "rag_citations": []}

    client = MultiServerMCPClient({"rag": RAG_MCP})
    tools = await client.get_tools()
    llm = get_agent_llm()
    agent = create_agent(llm, tools, system_prompt=_SYSTEM)
    result = await agent.ainvoke({"messages": [last_human]})

    answer = result["messages"][-1].content
    tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    citations = _extract_citations(tool_msgs)
    return {"rag_result": answer, "rag_citations": citations}
