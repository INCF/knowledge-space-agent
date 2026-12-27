"""Check the keywords passed from Gemini extraction to fuzzy search."""

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


@pytest.mark.parametrize(
    "query, keywords, expected",
    [
        ("Find UBERON:0000955", ["UBERON:0000955"], ["UBERON:0000955"]),
        ("EEG at 12:30", ["EEG", "12:30"], ["EEG", "12:30"]),
        ("MRI", [" MRI ", "MRI", "", None], ["MRI"]),
    ],
)
def test_fuzzy_search_receives_verbatim_keywords(
    monkeypatch, query, keywords, expected
):
    backend = Path(__file__).resolve().parents[1] / "backend"
    monkeypatch.syspath_prepend(str(backend))
    modules = (
        "google",
        "google.genai",
        "langgraph.graph",
        "retrieval",
        "ks_search_tool",
    )
    with patch.dict(sys.modules, {name: MagicMock() for name in modules}):
        sys.modules.pop("agents", None)
        import agents

    client = MagicMock()
    response = client.models.generate_content.return_value
    response.text = json.dumps({"keywords": keywords})
    monkeypatch.setattr(agents, "_require_llm_creds", lambda: None)
    monkeypatch.setattr(agents, "_get_genai_client", lambda: client)
    monkeypatch.setattr(
        agents, "general_search_async", AsyncMock(return_value={})
    )
    fuzzy = MagicMock(return_value=[])
    monkeypatch.setattr(agents, "global_fuzzy_keyword_search", fuzzy)

    extracted = asyncio.run(agents.call_gemini_for_keywords(query))
    asyncio.run(agents.KSSearchAgent().run(query, extracted))
    assert fuzzy.call_args.args[0] == expected
