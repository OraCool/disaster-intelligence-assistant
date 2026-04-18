"""Disaster-statistics specialist — calls the Pandas-backed disaster MCP server."""

from __future__ import annotations

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_mcp_adapters.client import MultiServerMCPClient

from config import DISASTER_MCP, get_agent_llm

from .state import AppState

_SYSTEM = SystemMessage(
    content="""You are a disaster-statistics assistant.

You have these tools (over a Pandas DataFrame of natural disasters):

  - `query_disasters_by_country(country, limit=20)`        — events for one country
  - `disasters_in_year_range(start_year, end_year, type?)` — yearly + type counts
  - `top_disasters_by_deaths(n=10, type?, country?)`       — N deadliest events
  - `get_disaster_stats(group_by="country|year|type|region")` — aggregated impact
  - `compare_countries(countries, metric="deaths|affected|damages|count")` — side-by-side
  - `list_disaster_types()`                                — discovery for valid type filters

Guidance:
- Pick the SINGLE tool that most directly answers the question. Avoid chained
  calls unless the user asks for a multi-step analysis.
- If you're unsure of a valid disaster_type, call `list_disaster_types()` first.
- Country names use plain English; substring matches work ('usa' → 'United States').
- Numbers in the dataset are sums; format large values with thousand separators
  in your final answer for readability.
- Present the result as a concise paragraph or short numbered list — do not dump
  raw JSON to the user."""
)


async def disaster_node(state: AppState) -> dict:
    """Run the disaster worker and return its answer."""
    last_human = next(
        (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        None,
    )
    if last_human is None:
        return {"disaster_result": "No question provided."}

    client = MultiServerMCPClient({"disaster": DISASTER_MCP})
    tools = await client.get_tools()
    llm = get_agent_llm()
    agent = create_agent(llm, tools, system_prompt=_SYSTEM)
    result = await agent.ainvoke({"messages": [last_human]})

    answer = result["messages"][-1].content
    return {"disaster_result": answer}
