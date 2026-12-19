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
    spec = importlib.util.spec_from_file_location("backend_agents_trace_test", agents_path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, stub_modules):
        spec.loader.exec_module(module)
    return module


agents = _load_agents_module()


class ConversationTraceTests(unittest.TestCase):
    def _make_assistant(self):
        assistant = agents.NeuroscienceAssistant()
        docs = [
            {
                "id": f"ds-{i}",
                "title": f"Dataset {i}",
                "source": "ks",
                "description": f"Description for dataset {i}",
                "score": 0.9 - i * 0.01,
            }
            for i in range(1, 31)
        ]

        async def fake_ainvoke(state):
            return {
                **state,
                "all_results": docs,
                "final_results": docs[:15],
                "effective_query": "human EEG",
                "intents": [agents.QueryIntent.DATA_DISCOVERY.value],
                "final_response": "Initial summary",
            }

        assistant.graph = types.SimpleNamespace(ainvoke=fake_ainvoke)
        return assistant

    def test_debug_false_returns_no_trace_and_preserves_handle_chat(self):
        assistant = self._make_assistant()

        async def run():
            text_only = await assistant.handle_chat("s1", "human EEG")
            text, trace = await assistant.handle_chat_with_trace("s1", "human EEG", debug=False)
            return text_only, text, trace

        text_only, text, trace = asyncio.run(run())
        self.assertEqual(text_only, "Initial summary")
        self.assertEqual(text, "Initial summary")
        self.assertIsNone(trace)

    def test_debug_true_returns_structured_trace_for_initial_and_followup(self):
        assistant = self._make_assistant()

        async def fake_synthesis(query, results, intents, start_number=1, previous_text=""):
            return "Followup summary"

        async def run():
            with patch.object(agents, "call_gemini_for_final_synthesis", fake_synthesis):
                text1, trace1 = await assistant.handle_chat_with_trace("s2", "human EEG", debug=True)
                text2, trace2 = await assistant.handle_chat_with_trace("s2", "more", debug=True)
                return text1, trace1, text2, trace2

        text1, trace1, text2, trace2 = asyncio.run(run())
        self.assertEqual(text1, "Initial summary")
        self.assertEqual(len(trace1["retrieved_documents"]), 15)
        self.assertEqual(trace1["retrieved_documents"][0]["id"], "ds-1")
        self.assertEqual(len(trace1["retrieval_scores"]), 15)
        self.assertEqual(trace1["effective_query"], "human EEG")
        self.assertIn("started_at", trace1["timestamps"])
        self.assertIn("completed_at", trace1["timestamps"])

        self.assertEqual(text2, "Followup summary")
        self.assertEqual(len(trace2["retrieved_documents"]), 15)
        self.assertEqual(trace2["retrieved_documents"][0]["id"], "ds-16")
        self.assertEqual(trace2["start_number"], 16)


if __name__ == "__main__":
    unittest.main()
