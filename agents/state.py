"""LangGraph shared state for the Disaster Intelligence Assistant."""

from typing import Annotated, Optional

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class AppState(TypedDict):
    """State passed between supervisor → workers → merge.

    messages:         Conversation history. Uses ``add_messages`` so each
                      node appends rather than overwrites.
    rag_result:       Plain-text answer from the RAG worker (or None).
    rag_citations:    Citation objects extracted from the RAG worker's tool
                      response so the UI can render attribution.
    disaster_result:  Plain-text answer from the disaster worker (or None).
    next:             Routing decision: 'rag' | 'disaster' | 'both' | 'end'.
    """

    messages: Annotated[list[AnyMessage], add_messages]
    rag_result: Optional[str]
    rag_citations: Optional[list[dict]]
    disaster_result: Optional[str]
    next: str
