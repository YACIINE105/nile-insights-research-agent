"""Unit tests for Nile Insights Persistent AI Research Assistant."""

from __future__ import annotations

import collections.abc
import inspect
import json
import os
import sys
import unittest
from pathlib import Path
from typing import get_args, get_origin, get_type_hints

from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import research_agent  # noqa: E402


class TestResearchAgent(unittest.TestCase):
    """Verify state schema, tool contract, checkpoint persistence, and thread isolation."""

    def test_agent_state_uses_add_messages_reducer(self) -> None:
        hints = get_type_hints(research_agent.AgentState, include_extras=True)
        self.assertIn("messages", hints)
        annotation = hints["messages"]
        args = get_args(annotation)
        self.assertGreaterEqual(len(args), 2)
        self.assertIs(get_origin(args[0]), collections.abc.Sequence)
        self.assertEqual(get_args(args[0]), (BaseMessage,))
        self.assertIs(args[1], research_agent.add_messages)

    def test_tavily_tool_typing_docstring_and_offline_payload(self) -> None:
        func = research_agent.tavily_market_search.func
        sig = inspect.signature(func)
        self.assertIn("query", sig.parameters)
        self.assertIn("max_results", sig.parameters)
        self.assertEqual(sig.parameters["max_results"].default, 3)

        hints = get_type_hints(func)
        self.assertIs(hints["query"], str)
        self.assertIs(hints["max_results"], int)
        self.assertIs(hints["return"], str)
        self.assertTrue(research_agent.tavily_market_search.description.strip())

        old_key = os.environ.pop("TAVILY_API_KEY", None)
        try:
            raw = research_agent.tavily_market_search.invoke(
                {"query": "Cairo Q3 commercial real estate occupancy", "max_results": 2}
            )
            payload = json.loads(raw)
            self.assertEqual(payload["source"], "offline_market_snapshot")
            self.assertEqual(len(payload["results"]), 2)
            self.assertIn("Cairo", payload["results"][0]["title"])
        finally:
            if old_key is not None:
                os.environ["TAVILY_API_KEY"] = old_key

    def test_graph_compiles_with_memory_saver_and_nodes(self) -> None:
        saver = MemorySaver()
        compiled = research_agent.build_research_graph(checkpointer=saver)
        self.assertIs(compiled.checkpointer, saver)
        nodes = set(compiled.get_graph().nodes.keys())
        self.assertIn("agent", nodes)
        self.assertIn("tools", nodes)

    def test_persistence_and_thread_isolation(self) -> None:
        # Force deterministic offline mode for reproducible unit verification.
        env_backup = {
            k: os.environ.pop(k, None)
            for k in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY", "TAVILY_API_KEY")
        }
        try:
            compiled = research_agent.build_research_graph(checkpointer=MemorySaver())
            cairo_cfg = {"configurable": {"thread_id": "nile_research_session_1"}}
            uae_cfg = {"configurable": {"thread_id": "uae_fmcg_session_2"}}

            turn_1 = compiled.invoke(
                {
                    "messages": [
                        HumanMessage(
                            content="Find Q3 Cairo commercial real estate occupancy and rent metrics."
                        )
                    ]
                },
                config=cairo_cfg,
            )
            tool_msgs = [m for m in turn_1["messages"] if isinstance(m, ToolMessage)]
            self.assertTrue(tool_msgs, "Expected ToolNode to emit a ToolMessage in Turn 1")
            self.assertIn("91.4%", str(turn_1["messages"][-1].content))

            turn_2 = compiled.invoke(
                {
                    "messages": [
                        HumanMessage(content="Summarize those metrics into three bullet points.")
                    ]
                },
                config=cairo_cfg,
            )
            # Turn 2 must retain Turn 1 messages and recall Cairo metrics without re-calling tools.
            self.assertGreater(len(turn_2["messages"]), len(turn_1["messages"]))
            self.assertEqual(
                len([m for m in turn_2["messages"] if isinstance(m, ToolMessage)]),
                len(tool_msgs),
            )
            self.assertIn("91.4%", str(turn_2["messages"][-1].content))

            # Separate thread must NOT see Cairo commercial real estate context.
            uae_turn_1 = compiled.invoke(
                {"messages": [HumanMessage(content="Research Q3 UAE FMCG quick-commerce growth.")]},
                config=uae_cfg,
            )
            self.assertIn("19.3%", str(uae_turn_1["messages"][-1].content))

            uae_isolation = compiled.invoke(
                {
                    "messages": [
                        HumanMessage(
                            content="What Cairo commercial real estate metrics did we discuss earlier?"
                        )
                    ]
                },
                config=uae_cfg,
            )
            isolation_reply = str(uae_isolation["messages"][-1].content).lower()
            self.assertIn("no cairo", isolation_reply)
            self.assertNotIn("91.4%", isolation_reply)

            cairo_state = compiled.get_state(cairo_cfg)
            uae_state = compiled.get_state(uae_cfg)
            self.assertEqual(
                len(cairo_state.values["messages"]),
                len(turn_2["messages"]),
            )
            self.assertEqual(
                len(uae_state.values["messages"]),
                len(uae_isolation["messages"]),
            )
        finally:
            for k, v in env_backup.items():
                if v is not None:
                    os.environ[k] = v

    def test_required_deliverables_and_docs_present(self) -> None:
        brief = (PROJECT_ROOT / "docs" / "nile_insights_brief.md").read_text(encoding="utf-8")
        self.assertNotIn("TODO FOR LEARNER", brief)
        self.assertNotIn("[Insert Technical Explanation Here]", brief)
        self.assertIn("MemorySaver", brief)
        self.assertIn("thread_id", brief)

        proposal = (PROJECT_ROOT / "docs" / "nile_insights_proposal.md").read_text(encoding="utf-8")
        for term in (
            "Mohammad Ashraf Elsayed",
            "Tariq Hassan",
            "Scratchpad Memory",
            "Window Memory",
            "Checkpoint Memory",
            "thread_id",
        ):
            self.assertIn(term, proposal)

        self.assertTrue((PROJECT_ROOT / "requirements.txt").is_file())
        self.assertTrue((PROJECT_ROOT / "README.md").is_file())


if __name__ == "__main__":
    unittest.main()
