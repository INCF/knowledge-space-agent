import asyncio
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch


def _load_agents_module():
    stub_modules = {}

    langgraph_mod = types.ModuleType("langgraph")
    langgraph_graph_mod = types.ModuleType("langgraph.graph")

    class _DummyStateGraph:
        def __init__(self, *args, **kwargs):
            pass

        def add_node(self, *args, **kwargs):
            pass

        def set_entry_point(self, *args, **kwargs):
            pass

        def add_edge(self, *args, **kwargs):
            pass

        def compile(self):
            return types.SimpleNamespace(ainvoke=None)

    langgraph_graph_mod.StateGraph = _DummyStateGraph
    langgraph_graph_mod.END = "__END__"
    stub_modules["langgraph"] = langgraph_mod
    stub_modules["langgraph.graph"] = langgraph_graph_mod

    ks_mod = types.ModuleType("ks_search_tool")
    ks_mod.general_search = lambda *a, **kw: []
    ks_mod.general_search_async = lambda *a, **kw: []
    ks_mod.global_fuzzy_keyword_search = lambda *a, **kw: []
    stub_modules["ks_search_tool"] = ks_mod

    retrieval_mod = types.ModuleType("retrieval")
    retrieval_mod.get_retriever = lambda *a, **kw: None
    stub_modules["retrieval"] = retrieval_mod

    google_mod = types.ModuleType("google")
    genai_mod = types.ModuleType("google.genai")
    genai_types_mod = types.ModuleType("google.genai.types")
    genai_mod.types = genai_types_mod
    google_mod.genai = genai_mod
    stub_modules["google"] = google_mod
    stub_modules["google.genai"] = genai_mod
    stub_modules["google.genai.types"] = genai_types_mod

    agents_path = Path(__file__).resolve().parent / "agents.py"
    spec = importlib.util.spec_from_file_location("backend_agents_under_test", agents_path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, stub_modules):
        spec.loader.exec_module(module)
    return module


agents = _load_agents_module()


def _make_datasets(count: int):
    return [{"id": f"ds-{i}", "title": f"Dataset {i}"} for i in range(1, count + 1)]


class ChatContinuationOffsetTests(unittest.TestCase):
    def _make_assistant(self, total_datasets: int):
        assistant = agents.NeuroscienceAssistant()
        all_results = _make_datasets(total_datasets)
        captured_calls = []

        async def fake_ainvoke(state):
            initial = all_results[:15]
            captured_calls.append(("initial", 1, [d["id"] for d in initial]))
            return {
                **state,
                "all_results": all_results,
                "final_results": initial,
                "effective_query": state["query"],
                "intents": [agents.QueryIntent.DATA_DISCOVERY.value],
                "final_response": "initial response",
            }

        async def fake_synthesis(query, results, intents, start_number=1, previous_text=""):
            ids = [d["id"] for d in results]
            captured_calls.append(("followup", start_number, ids))
            return f"items {start_number}..{start_number + len(ids) - 1}"

        assistant.graph = types.SimpleNamespace(ainvoke=fake_ainvoke)
        return assistant, captured_calls, fake_synthesis

    def test_variable_page_sizes_do_not_repeat_datasets(self):
        assistant, calls, fake_synthesis = self._make_assistant(30)

        async def run():
            with patch.object(agents, "call_gemini_for_final_synthesis", fake_synthesis):
                await assistant.handle_chat("s1", "human EEG datasets")
                await assistant.handle_chat("s1", "next 5")
                await assistant.handle_chat("s1", "next 10")
                end_msg = await assistant.handle_chat("s1", "next 5")
                return end_msg

        end_msg = asyncio.run(run())
        self.assertEqual(calls[0], ("initial", 1, [f"ds-{i}" for i in range(1, 16)]))
        self.assertEqual(calls[1], ("followup", 16, [f"ds-{i}" for i in range(16, 21)]))
        self.assertEqual(calls[2], ("followup", 21, [f"ds-{i}" for i in range(21, 31)]))
        self.assertEqual(len(calls), 3)
        self.assertIn("reached the end of the results", end_msg)

    def test_partial_final_page_and_reset(self):
        assistant, calls, fake_synthesis = self._make_assistant(25)

        async def run():
            with patch.object(agents, "call_gemini_for_final_synthesis", fake_synthesis):
                await assistant.handle_chat("s2", "rat fMRI")
                await assistant.handle_chat("s2", "next 7")
                await assistant.handle_chat("s2", "next 10")
                await assistant.handle_chat("s2", "mouse EEG", reset=True)

        asyncio.run(run())
        self.assertEqual(calls[1], ("followup", 16, [f"ds-{i}" for i in range(16, 23)]))
        self.assertEqual(calls[2], ("followup", 23, [f"ds-{i}" for i in range(23, 26)]))
        self.assertEqual(calls[3], ("initial", 1, [f"ds-{i}" for i in range(1, 16)]))

    def test_failed_synthesis_preserves_legacy_state_and_page_size(self):
        assistant = agents.NeuroscienceAssistant()
        all_results = _make_datasets(30)
        assistant.session_memory["legacy"] = {
            "all_results": all_results,
            "page": 1,
            "page_size": 15,
            "effective_query": "human EEG",
            "intents": [agents.QueryIntent.DATA_DISCOVERY.value],
            "last_text": "initial text",
        }
        calls = []

        async def flaky_synthesis(query, results, intents, start_number=1, previous_text=""):
            if len(calls) == 0:
                calls.append(("fail", start_number, [d["id"] for d in results]))
                raise RuntimeError("transient synthesis error")
            calls.append(("ok", start_number, [d["id"] for d in results]))
            return f"items {start_number}..{start_number + len(results) - 1}"

        async def run():
            with patch.object(agents, "call_gemini_for_final_synthesis", flaky_synthesis):
                err_resp = await assistant.handle_chat("legacy", "next 5")
                retry_resp = await assistant.handle_chat("legacy", "more")
                return err_resp, retry_resp

        err_resp, retry_resp = asyncio.run(run())
        self.assertEqual(err_resp, "Unable to process your request. Please try again.")
        self.assertEqual(calls[0], ("fail", 16, [f"ds-{i}" for i in range(16, 21)]))
        self.assertEqual(calls[1], ("ok", 16, [f"ds-{i}" for i in range(16, 31)]))
        self.assertEqual(retry_resp, "items 16..30")
        self.assertEqual(assistant.session_memory["legacy"]["next_offset"], 30)
        self.assertEqual(assistant.session_memory["legacy"]["page_size"], 15)


if __name__ == "__main__":
    unittest.main()
