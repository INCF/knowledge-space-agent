"""Distinguish invalid upstream JSON from invalid local input."""

from pathlib import Path

import pytest
import requests


@pytest.fixture
def api(monkeypatch):
    backend = Path(__file__).resolve().parents[1] / "backend"
    monkeypatch.syspath_prepend(str(backend))
    from knowledgespace_api import KnowledgeSpaceAPI

    return KnowledgeSpaceAPI()


@pytest.mark.parametrize(
    "method, args",
    [
        ("search_and_format", ("EEG",)),
        ("search_and_format", ("MRI", "source")),
        ("get_dataset_info", ("source", "dataset")),
    ],
)
def test_invalid_json_is_a_response_error(api, monkeypatch, method, args):
    response = requests.Response()
    response.status_code = 200
    response._content = b"<html>temporarily unavailable</html>"
    monkeypatch.setattr(requests, "get", lambda *a, **kw: response)
    result = getattr(api, method)(*args)
    assert result == "Knowledge Space API returned invalid JSON."


def test_empty_query_is_still_an_input_error(api):
    result = api.search_and_format(" ")
    assert result == "Input error: query cannot be empty"


def test_valid_response_still_formats_results(api, monkeypatch):
    response = requests.Response()
    response.status_code = 200
    response._content = b'{"results": [{"id":"1","dc":{"title":"EEG"}}]}'
    monkeypatch.setattr(requests, "get", lambda *a, **kw: response)
    assert "1: EEG" in api.search_and_format("EEG")
