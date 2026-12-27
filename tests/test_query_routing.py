"""Exercise chat routing without loading model or retrieval dependencies."""

import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


@pytest.fixture
def assistant(monkeypatch):
    dependencies = (
        "google",
        "google.genai",
        "langgraph.graph",
        "ks_search_tool",
        "retrieval",
    )
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "backend")
    )
    with patch.dict(sys.modules, {name: MagicMock() for name in dependencies}):
        import agents

    async def search(state):
        query = state["query"]
        results = [{"id": i} for i in range(30)]
        return {
            **state,
            "effective_query": query,
            "all_results": results,
            "final_results": results[:15],
            "final_response": query,
        }

    graph = MagicMock()
    graph.ainvoke = AsyncMock(side_effect=search)
    monkeypatch.setattr(
        agents.NeuroscienceAssistant, "_build_graph", lambda self: graph
    )
    synthesize = AsyncMock(return_value="previous results")
    monkeypatch.setattr(agents, "call_gemini_for_final_synthesis", synthesize)
    return agents.NeuroscienceAssistant()


@pytest.mark.parametrize(
    "previous_search", [False, True], ids=["fresh", "after-eeg"]
)
def test_numbered_discovery_starts_search(assistant, previous_search):
    if previous_search:
        asyncio.run(assistant.handle_chat("session", "EEG datasets"))

    query = "Show 5 MRI datasets"
    assert asyncio.run(assistant.handle_chat("session", query)) == query
    assert assistant.graph.ainvoke.await_args.args[0]["query"] == query


@pytest.mark.parametrize(
    "command",
    [
        "more",
        "next",
        "continue",
        "more please",
        "show more",
        "keep going",
        "next 5",
        "more 5",
        "show 5",
        "  SHOW  5  ",
    ],
)
def test_standalone_commands_continue_previous_search(assistant, command):
    asyncio.run(assistant.handle_chat("session", "EEG datasets"))
    response = asyncio.run(assistant.handle_chat("session", command))
    assert response == "previous results"
    assistant.graph.ainvoke.assert_awaited_once()


def test_reset_removes_previous_results(assistant):
    asyncio.run(assistant.handle_chat("session", "EEG datasets"))
    response = asyncio.run(
        assistant.handle_chat("session", "show 5", reset=True)
    )
    assert response.startswith("There are no earlier results")
