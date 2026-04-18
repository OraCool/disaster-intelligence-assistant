"""Supervisor — classifies the user's intent and sets the routing decision."""

from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from config import get_llm

from .state import AppState


class _Route(BaseModel):
    """Structured-output schema for the supervisor's routing decision."""

    destination: Literal["rag", "disaster", "both", "end"]
    reason: str


_SYSTEM = SystemMessage(
    content="""You are a routing assistant for a Disaster Intelligence chatbot.
Choose ONE destination based on what the user is asking:

  rag       — the user wants explanatory or qualitative knowledge about
              disasters: causes, mitigation, impact mechanics, history
              (e.g. "Why are tsunamis deadly?", "How do levees work?")

  disaster  — the user wants STATISTICS or QUANTITATIVE answers from the
              disaster dataset: rankings, counts, time series, country
              comparisons (e.g. "Top 10 deadliest earthquakes",
              "How many floods hit Bangladesh since 2000?")

  both      — the question genuinely needs BOTH a narrative explanation
              AND statistics (e.g. "Why are tropical cyclones deadly,
              and which countries suffered the most cyclone deaths?")

  end       — greetings, small talk, off-topic, or anything neither tool
              can answer

Respond with the destination and a brief reason."""
)


async def supervisor_node(state: AppState) -> dict:
    """Classify the latest user message and return a routing decision."""
    last_human = next(
        (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        None,
    )
    if last_human is None:
        return {"next": "end"}

    llm = get_llm()
    router = llm.with_structured_output(_Route)
    result: _Route = await router.ainvoke([_SYSTEM, last_human])
    return {"next": result.destination}
