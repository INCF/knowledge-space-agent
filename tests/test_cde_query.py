"""Verify CDE identifiers survive HTTP query serialization."""

from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
import requests


@pytest.mark.parametrize("identifier", ["EEG", "Na+", "A&B", "CDE#12"])
def test_cde_identifier_round_trip(monkeypatch, identifier):
    backend = Path(__file__).resolve().parents[1] / "backend"
    monkeypatch.syspath_prepend(str(backend))
    from knowledgespace_api import get_cde

    def send(session, request, **kwargs):
        query = parse_qs(urlsplit(request.url).query)
        assert query == {"q": [identifier]}
        response = requests.Response()
        response.status_code = 200
        response._content = b'{"results": []}'
        return response

    monkeypatch.setattr(requests.Session, "send", send)
    assert get_cde(identifier) == {"results": []}
