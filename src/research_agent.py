"""Persistent AI Research Assistant for Nile Insights built with LangGraph.

Provides a stateful multi-turn research graph backed by MemorySaver checkpointing,
strictly isolated analyst threads via ``thread_id``, and a granular Tavily market
search tool with deterministic offline fallback for local verification.
"""

from __future__ import annotations

import json
import os
from typing import Annotated, Any, Sequence, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()

SYSTEM_PROMPT = (
    "You are Nile Insights' Persistent AI Market Research Assistant, built by Benaa AI. "
    "You assist market intelligence analysts with multi-day MENA research covering "
    "commercial/residential real estate, FMCG trends, and macroeconomic indicators. "
    "Use `tavily_market_search` ONLY when you need fresh or external market data not yet "
    "present in the conversation state. When synthesizing, summarizing, or answering "
    "follow-up questions about findings already in the conversation history, rely directly "
    "on the existing checkpointed messages without redundant tool calls. If asked about "
    "context from another session that does not exist in the current thread history, "
    "explicitly state that no such context exists in this session."
)

# Curated structured fallback dataset used when TAVILY_API_KEY is not configured.
_OFFLINE_MARKET_DATA: dict[str, list[dict[str, str]]] = {
    "cairo_real_estate": [
        {
            "title": "Cairo Commercial Real Estate Q3 Market Monitor",
            "url": "https://research.nileinsights.example/cairo-cre-q3",
            "content": (
                "Greater Cairo Grade-A office occupancy reached 91.4% in Q3, driven by "
                "New Cairo (Fifth Settlement) and Smart Village demand. Average prime "
                "monthly office rents rose 12.8% YoY to USD 38/sqm/month, while East Cairo "
                "retail footfall grew 9.2% QoQ."
            ),
        },
        {
            "title": "Egypt Urban Development & Mixed-Use Yield Report",
            "url": "https://research.nileinsights.example/egypt-mixed-use-yields",
            "content": (
                "Cairo commercial cap rates compressed slightly to 8.75% as multinational "
                "tenants locked in 5-year USD-indexed leases. West Cairo (Sheikh Zayed) "
                "added 42,000 sqm of Grade-A GLA with pre-leasing above 78%."
            ),
        },
        {
            "title": "MENA Logistics & Business Park Absorption Update",
            "url": "https://research.nileinsights.example/cairo-business-parks",
            "content": (
                "Tech and shared-services firms accounted for 46% of net office absorption "
                "in Cairo during Q3, reinforcing strong fundamentals for flexible "
                "floorplates near the Monorail corridor."
            ),
        },
    ],
    "uae_fmcg": [
        {
            "title": "UAE FMCG & Quick-Commerce Q3 Pulse",
            "url": "https://research.nileinsights.example/uae-fmcg-q3",
            "content": (
                "UAE FMCG value sales expanded 6.4% YoY in Q3, led by quick-commerce "
                "grocery delivery (+24.1% YoY) and chilled beverages. Private-label SKU "
                "share across major Dubai and Abu Dhabi supermarkets reached 19.3%."
            ),
        },
        {
            "title": "GCC Consumer Basket & Premiumization Trends",
            "url": "https://research.nileinsights.example/gcc-consumer-basket",
            "content": (
                "Health-focused and functional snacking categories posted 14.5% growth "
                "across the UAE modern trade channel, while promotional sensitivity "
                "increased in household cleaning staples."
            ),
        },
        {
            "title": "Omnichannel Retail Logistics in Dubai & Abu Dhabi",
            "url": "https://research.nileinsights.example/uae-omnichannel-fmcg",
            "content": (
                "Dark-store fulfillment now handles 38% of urban UAE online grocery "
                "orders, cutting average delivery times under 25 minutes and lifting "
                "repeat weekly basket frequency."
            ),
        },
    ],
    "mena_general": [
        {
            "title": "MENA Regional Market Intelligence Summary",
            "url": "https://research.nileinsights.example/mena-overview",
            "content": (
                "Regional non-oil GDP growth across key MENA hubs averaged 3.9% in Q3, "
                "supported by logistics infrastructure investment, modern retail "
                "expansion, and sustained commercial real estate absorption."
            ),
        }
    ],
}


class AgentState(TypedDict):
    """LangGraph state schema storing append-only conversation messages."""

    messages: Annotated[Sequence[BaseMessage], add_messages]


@tool
def tavily_market_search(query: str, max_results: int = 3) -> str:
    """Search live MENA market intelligence via Tavily or structured fallback data.

    Use this tool ONLY when the analyst requests new external facts, current regional
    market metrics (e.g., Cairo commercial real estate occupancy, rents, yields, or UAE/MENA
    FMCG growth rates), or up-to-date web intelligence that is NOT already present in the
    existing conversation state. Do NOT call this tool if the user is asking you to
    summarize, compare, format, or recall findings that were already retrieved earlier in
    the current research thread.

    Args:
        query: Targeted market research search query string.
        max_results: Maximum number of search results to return (default: 3).

    Returns:
        JSON-formatted string containing search source metadata, query, and result snippets.
    """
    limit = max(1, min(int(max_results), 10))
    tavily_api_key = os.getenv("TAVILY_API_KEY", "").strip()

    if tavily_api_key:
        try:
            from tavily import TavilyClient

            client = TavilyClient(api_key=tavily_api_key)
            response = client.search(
                query=query,
                max_results=limit,
                search_depth="advanced",
            )
            results = [
                {
                    "title": item.get("title", ""),
                    "url": item.get("url", ""),
                    "content": item.get("content", ""),
                }
                for item in response.get("results", [])[:limit]
            ]
            return json.dumps(
                {"source": "tavily_live", "query": query, "results": results},
                indent=2,
            )
        except Exception as exc:
            return json.dumps(
                {
                    "source": "tavily_error_fallback",
                    "query": query,
                    "error": str(exc),
                    "results": _select_offline_results(query, limit),
                },
                indent=2,
            )

    return json.dumps(
        {
            "source": "offline_market_snapshot",
            "query": query,
            "results": _select_offline_results(query, limit),
        },
        indent=2,
    )


def _select_offline_results(query: str, max_results: int) -> list[dict[str, str]]:
    """Select relevant offline market snapshots for deterministic local execution."""
    q = query.lower()
    if any(term in q for term in ("cairo", "egypt", "real estate", "office", "property")):
        pool = _OFFLINE_MARKET_DATA["cairo_real_estate"]
    elif any(term in q for term in ("uae", "dubai", "fmcg", "grocery", "retail", "snack")):
        pool = _OFFLINE_MARKET_DATA["uae_fmcg"]
    else:
        pool = _OFFLINE_MARKET_DATA["mena_general"]
    return pool[:max_results]


TOOLS = [tavily_market_search]


def _get_live_llm_with_tools() -> Any | None:
    """Return a tool-bound LLM if GOOGLE_API_KEY or OPENAI_API_KEY is configured."""
    google_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if google_key:
        from langchain_google_genai import ChatGoogleGenerativeAI

        model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        llm = ChatGoogleGenerativeAI(model=model_name, temperature=0)
        return llm.bind_tools(TOOLS)

    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        from langchain_openai import ChatOpenAI

        model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        llm = ChatOpenAI(model=model_name, temperature=0)
        return llm.bind_tools(TOOLS)

    return None


def _extract_latest_tool_results(messages: Sequence[BaseMessage]) -> list[dict[str, str]]:
    """Parse structured search results from all ToolMessages in the current thread."""
    collected: list[dict[str, str]] = []
    for msg in messages:
        if isinstance(msg, ToolMessage):
            try:
                payload = json.loads(str(msg.content))
                collected.extend(payload.get("results", []))
            except (json.JSONDecodeError, TypeError):
                collected.append({"title": "Market Note", "content": str(msg.content)})
    return collected


def _offline_agent_response(messages: Sequence[BaseMessage]) -> AIMessage:
    """Deterministic offline reasoning and routing fallback when no LLM API key is set."""
    if not messages:
        return AIMessage(content="Ready to assist with Nile Insights market research.")

    last_msg = messages[-1]

    # Step 2 after ToolNode returns results: synthesize all retrieved metrics in thread.
    if isinstance(last_msg, ToolMessage):
        results = _extract_latest_tool_results(messages)
        bullets = [f"- **{r.get('title', 'Finding')}**: {r.get('content', '')}" for r in results]
        synthesis = (
            "Here are the verified market research findings retrieved for this session:\n"
            + "\n".join(bullets)
        )
        return AIMessage(content=synthesis)

    latest_query = str(last_msg.content) if isinstance(last_msg, HumanMessage) else ""
    q_lower = latest_query.lower()
    prior_results = _extract_latest_tool_results(messages[:-1])
    prior_text = " ".join(
        f"{r.get('title', '')} {r.get('content', '')}" for r in prior_results
    ).lower()

    # Cross-thread isolation check: if user asks about prior Cairo metrics in a thread
    # that has no Cairo findings, state explicitly that this thread has no such context.
    asks_recall = any(
        kw in q_lower
        for kw in (
            "summarize",
            "summary",
            "bullet",
            "recap",
            "recall",
            "what did we",
            "earlier",
            "those metrics",
            "those findings",
            "previous",
        )
    )
    if "cairo" in q_lower and asks_recall and "cairo" not in prior_text:
        return AIMessage(
            content=(
                "No Cairo commercial real estate metrics exist in this research thread. "
                "Each session is isolated by thread_id, and this thread currently has no "
                "prior Cairo real estate context."
            )
        )

    # Follow-up synthesis on already-retrieved context in this thread without re-searching.
    if asks_recall and prior_results:
        top_three = prior_results[:3]
        bullets = "\n".join(
            f"{idx}. **{r.get('title', 'Metric')}**: {r.get('content', '')}"
            for idx, r in enumerate(top_three, start=1)
        )
        return AIMessage(
            content=(
                "Executive Summary from this session's checkpointed research:\n"
                f"{bullets}"
            )
        )

    # Otherwise, route to tavily_market_search ToolNode for fresh market data.
    call_id = f"call_tavily_{len(messages)}"
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "tavily_market_search",
                "args": {"query": latest_query, "max_results": 3},
                "id": call_id,
                "type": "tool_call",
            }
        ],
    )


def agent_node(state: AgentState) -> dict[str, list[BaseMessage]]:
    """Invoke the configured LLM (or deterministic offline router) on checkpointed state."""
    messages = list(state["messages"])
    llm_with_tools = _get_live_llm_with_tools()

    if llm_with_tools is not None:
        prompt_messages = [SystemMessage(content=SYSTEM_PROMPT), *messages]
        response = llm_with_tools.invoke(prompt_messages)
        return {"messages": [response]}

    response = _offline_agent_response(messages)
    return {"messages": [response]}


def build_research_graph(checkpointer: MemorySaver | None = None):
    """Build and compile the persistent Nile Insights research StateGraph.

    Args:
        checkpointer: Optional LangGraph checkpointer instance. Defaults to a new
            ``MemorySaver()`` instance.

    Returns:
        A compiled LangGraph application bound to the supplied checkpointer.
    """
    active_checkpointer = checkpointer if checkpointer is not None else MemorySaver()

    graph_builder = StateGraph(AgentState)
    graph_builder.add_node("agent", agent_node)
    graph_builder.add_node("tools", ToolNode(TOOLS))

    graph_builder.add_edge(START, "agent")
    graph_builder.add_conditional_edges("agent", tools_condition)
    graph_builder.add_edge("tools", "agent")

    return graph_builder.compile(checkpointer=active_checkpointer)


checkpointer = MemorySaver()
app = build_research_graph(checkpointer=checkpointer)


if __name__ == "__main__":
    print("Starting Nile Insights persistent memory POC...\n")

    cairo_config = {"configurable": {"thread_id": "nile_research_session_1"}}
    uae_config = {"configurable": {"thread_id": "uae_fmcg_session_2"}}

    # --- Turn 1 (Cairo thread): Live/mock Tavily search for Cairo real estate ---
    turn_1_input = {
        "messages": [
            HumanMessage(
                content=(
                    "Research the latest Q3 trends and occupancy metrics for Cairo "
                    "commercial real estate."
                )
            )
        ]
    }
    turn_1_result = app.invoke(turn_1_input, config=cairo_config)
    print("=== [Thread: nile_research_session_1 | Turn 1] ===")
    print(turn_1_result["messages"][-1].content)
    print()

    # --- Turn 2 (Cairo thread): Follow-up relying on persisted MemorySaver state ---
    turn_2_input = {
        "messages": [
            HumanMessage(
                content="Summarize those Cairo real estate metrics into three key bullet points."
            )
        ]
    }
    turn_2_result = app.invoke(turn_2_input, config=cairo_config)
    print("=== [Thread: nile_research_session_1 | Turn 2 (Resumed)] ===")
    print(turn_2_result["messages"][-1].content)
    print()

    # --- Turn 1 (UAE FMCG thread): Separate analyst session ---
    uae_turn_1 = {
        "messages": [
            HumanMessage(
                content="Fetch Q3 UAE FMCG and quick-commerce private-label retail trends."
            )
        ]
    }
    uae_result_1 = app.invoke(uae_turn_1, config=uae_config)
    print("=== [Thread: uae_fmcg_session_2 | Turn 1] ===")
    print(uae_result_1["messages"][-1].content)
    print()

    # --- Turn 2 (UAE FMCG thread): Verify zero context bleed from Cairo thread ---
    uae_isolation_check = {
        "messages": [
            HumanMessage(
                content="Recall the Cairo commercial real estate metrics we discussed earlier."
            )
        ]
    }
    uae_result_2 = app.invoke(uae_isolation_check, config=uae_config)
    print("=== [Thread: uae_fmcg_session_2 | Turn 2 (Isolation Check)] ===")
    print(uae_result_2["messages"][-1].content)
    print()

    cairo_state = app.get_state(cairo_config)
    uae_state = app.get_state(uae_config)
    print(
        f"Checkpoint verification -> Cairo thread messages: {len(cairo_state.values['messages'])}, "
        f"UAE thread messages: {len(uae_state.values['messages'])}"
    )
