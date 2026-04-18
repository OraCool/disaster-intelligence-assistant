"""Disaster Intelligence Assistant — Streamlit chat interface.

Streams supervisor → worker → merge events into a status panel and renders
RAG citations as an expandable source list under each AI response.

Usage:
    streamlit run app.py
"""

from __future__ import annotations

import asyncio
import json
import os

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from agents.graph import app_graph
from config import (
    ANTHROPIC_AGENT_MODEL,
    APP_ICON,
    APP_TITLE,
    LLM_PROVIDERS,
    MAX_CHAT_HISTORY,
    OPENAI_AGENT_MODEL,
)

# ── Streaming step visibility ────────────────────────────────────────────────
_GRAPH_NODES = {"supervisor", "rag", "disaster", "merge"}
_NODE_LABELS = {
    "supervisor": "Supervisor: classifying query",
    "rag": "RAG agent: searching knowledge base",
    "disaster": "Disaster agent: querying CSV",
    "merge": "Merge: combining results",
}
_ROUTE_LABELS = {
    "rag": "knowledge only",
    "disaster": "statistics only",
    "both": "knowledge + statistics (parallel)",
    "end": "no specialist needed",
}
_MAX_INPUT_CHARS = 120


def _fmt_tool_input(raw_input) -> str:
    text = (
        json.dumps(raw_input, ensure_ascii=False)
        if isinstance(raw_input, dict)
        else str(raw_input)
    )
    return text[:_MAX_INPUT_CHARS] + "…" if len(text) > _MAX_INPUT_CHARS else text


async def _run_graph_with_steps(
    state: dict, status_container
) -> tuple[AIMessage, list[dict]]:
    """Drive astream_events and capture the final message + RAG citations."""
    final_message: AIMessage | None = None
    final_citations: list[dict] = []
    active_nodes: set[str] = set()

    async for event in app_graph.astream_events(state, version="v2"):
        kind = event["event"]
        # `name` is the LangGraph chain/runnable name; `lg_node` is the graph node
        # that owns this event (needed to scope chat-model events to known nodes).
        name = event.get("name", "")
        lg_node = event.get("metadata", {}).get("langgraph_node", "")

        if (
            kind == "on_chain_start"
            and name in _GRAPH_NODES
            and name not in active_nodes  # deduplicate: LangGraph fires nested starts
        ):
            active_nodes.add(name)
            status_container.write(f"**{_NODE_LABELS[name]}**")

        elif kind == "on_chain_end" and name == "supervisor":
            dest = event.get("data", {}).get("output", {}).get("next", "?")
            status_container.write(f"  Routing: **{_ROUTE_LABELS.get(dest, dest)}**")
            active_nodes.discard("supervisor")

        elif kind == "on_chain_end" and name == "rag":
            cites = event.get("data", {}).get("output", {}).get("rag_citations") or []
            if cites:
                final_citations = cites
            active_nodes.discard("rag")

        elif kind == "on_chain_end" and name == "merge":
            msgs = event.get("data", {}).get("output", {}).get("messages", [])
            if msgs:
                final_message = msgs[-1]
            active_nodes.discard("merge")

        elif kind == "on_chain_end" and name in _GRAPH_NODES:
            active_nodes.discard(name)

        elif kind == "on_chat_model_start" and lg_node in _GRAPH_NODES:
            # Show which model is running and in which graph node.
            status_container.write(f"  LLM: `{name}` in `{lg_node}`")

        elif kind == "on_tool_start":
            fmt = _fmt_tool_input(event.get("data", {}).get("input", {}))
            status_container.write(f"  Tool call: **{name}**({fmt})")

        elif kind == "on_tool_end":
            status_container.write(f"  Tool done: **{name}** — result received")

    return final_message or AIMessage(content="(no response)"), final_citations


def _render_citations(citations: list[dict]) -> None:
    if not citations:
        return
    with st.expander(f"📚 Sources ({len(citations)})", expanded=False):
        for c in citations:
            cid = c.get("id", "?")
            source = c.get("source", "unknown")
            snippet = c.get("snippet", "").replace("\n", " ")
            st.markdown(f"**[{cid}] {source}**")
            st.caption(snippet)


# ── Page configuration ────────────────────────────────────────────────────────
st.set_page_config(page_title=APP_TITLE, page_icon=APP_ICON, layout="centered")

# ── Sidebar — LLM provider selector ──────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Model Settings")

    provider = st.selectbox(
        "LLM Provider",
        options=list(LLM_PROVIDERS.keys()),
        index=0,
        format_func=lambda p: {
            "anthropic": "Anthropic (Claude)",
            "openai": "OpenAI (GPT)",
        }[p],
    )
    model = st.selectbox("Model", options=LLM_PROVIDERS[provider], index=0)

    os.environ["LLM_PROVIDER"] = provider
    os.environ["LLM_MODEL"] = model

    st.divider()
    agent_model = (
        ANTHROPIC_AGENT_MODEL if provider == "anthropic" else OPENAI_AGENT_MODEL
    )
    st.caption(f"**Supervisor:** `{model}`")
    st.caption(f"**Agents:** `{agent_model}` *(tool-calling loops)*")

    if provider == "openai" and not os.getenv("OPENAI_API_KEY"):
        st.warning("Set `OPENAI_API_KEY` in `.env` to use OpenAI.")
    if provider == "anthropic" and not os.getenv("ANTHROPIC_API_KEY"):
        st.warning("Set `ANTHROPIC_API_KEY` in `.env` to use Anthropic.")
    if not os.getenv("OPENAI_API_KEY"):
        st.warning("RAG embeddings require `OPENAI_API_KEY`.")

    st.divider()
    if st.button("🗑️ Clear chat"):
        st.session_state.messages = []
        st.session_state.citations = {}
        st.rerun()

# ── Title ─────────────────────────────────────────────────────────────────────
st.title(f"{APP_ICON} {APP_TITLE}")
st.caption(
    "Ask qualitative questions (knowledge base) or quantitative ones "
    "(historical disaster CSV) — or both at once."
)

# ── Session state ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "citations" not in st.session_state:
    # Map: index in messages → list of citation dicts (only for AI responses)
    st.session_state.citations = {}

# ── Render chat history ───────────────────────────────────────────────────────
for i, msg in enumerate(st.session_state.messages):
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.markdown(msg.content)
        if role == "assistant":
            _render_citations(st.session_state.citations.get(i, []))

# ── Chat input ────────────────────────────────────────────────────────────────
if prompt := st.chat_input("Ask about disaster knowledge or statistics…"):
    user_msg = HumanMessage(content=prompt)
    st.session_state.messages.append(user_msg)

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        history = st.session_state.messages[-MAX_CHAT_HISTORY:]
        state = {
            "messages": history,
            "rag_result": None,
            "rag_citations": None,
            "disaster_result": None,
            "next": "",
        }

        with st.status("Working…", expanded=True) as status_box:
            ai_msg, citations = asyncio.run(_run_graph_with_steps(state, status_box))
            status_box.update(label="Done", state="complete", expanded=False)

        st.markdown(ai_msg.content)
        _render_citations(citations)

    st.session_state.messages.append(ai_msg)
    st.session_state.citations[len(st.session_state.messages) - 1] = citations
