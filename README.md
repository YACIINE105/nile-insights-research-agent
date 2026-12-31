# Nile Insights Persistent AI Research Assistant

A persistent, thread-isolated market intelligence research assistant built with **LangGraph**, **LangChain**, and **Tavily** for Nile Insights (architected by Benaa AI).

## Overview

Market research analysts investigating MENA real estate or FMCG sectors frequently conduct multi-day investigations across multiple topics. Standard stateless LLM sessions lose context when a session resets or risk leaking insights across concurrent topics.

This project solves both problems using:
- **Typed Graph State (`AgentState`)**: Stores an append-only message history using `Annotated[Sequence[BaseMessage], add_messages]`.
- **Granular Search Tooling (`tavily_market_search`)**: Strictly typed `@tool` inside a dedicated `ToolNode` routed via `tools_condition`, with live `TavilyClient` integration (`TAVILY_API_KEY`) and deterministic offline market snapshots when no key is set.
- **Checkpoint Persistence (`MemorySaver`)**: Compiled directly into the `StateGraph` (`graph_builder.compile(checkpointer=checkpointer)`) to preserve full conversation and tool-call history across turns.
- **Session Isolation (`thread_id`)**: Separates analyst investigations cleanly via `config={"configurable": {"thread_id": "..."}}`.

## Architecture

```
START ──▶ agent ──(tools_condition)──▶ tools (tavily_market_search) ──▶ agent
            │
            └──(no tool calls)──▶ END

Checkpointer: MemorySaver (keyed by config["configurable"]["thread_id"])
```

## Project Structure

```
nile_insights_project/
├── src/
│   └── research_agent.py          # LangGraph StateGraph, MemorySaver, and Tavily tool
├── docs/
│   ├── nile_insights_brief.md     # Architectural brief with MemorySaver & thread_id overview
│   └── nile_insights_proposal.md  # Client proposal comparing memory architectures
├── tests/
│   └── test_research_agent.py     # Unit tests for persistence, tooling, and thread isolation
├── requirements.txt               # Python dependencies
└── README.md
```

## Setup & Usage

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Optional environment variables** (create a `.env` file or export in your shell):
   - `TAVILY_API_KEY`: Enables live Tavily market web searches (falls back to structured MENA market snapshots when unset).
   - `GOOGLE_API_KEY` or `OPENAI_API_KEY`: Enables live Gemini (`ChatGoogleGenerativeAI`) or OpenAI (`ChatOpenAI`) reasoning (falls back to deterministic offline routing/synthesis when unset).

3. **Run the multi-turn & isolation demonstration**:
   ```bash
   python src/research_agent.py
   ```

4. **Run the automated test suite**:
   ```bash
   python -m unittest discover -s tests -v
   ```
