from __future__ import annotations

from services.web_search import TavilySearchProvider


def test_tavily_source_ids_are_stable_and_url_based() -> None:
    response = {
        "results": [
            {"title": "A", "url": "https://example.com/a", "content": "alpha", "score": 0.8},
            {"title": "B", "url": "https://example.com/b", "content": "beta", "score": 0.7},
        ]
    }
    provider = TavilySearchProvider(api_key="token", requester=lambda *args: response)

    first = provider.search("first query", max_results=2)
    second = provider.search("second query", max_results=2)

    assert first[0].source_id == second[0].source_id
    assert first[0].source_id != first[1].source_id
    assert first[0].source_id.startswith("TAV-")


def test_tavily_bounds_long_followup_and_reports_http_status():
    from urllib.error import HTTPError
    import pytest
    from services.web_search import SearchRequestError

    def reject(url, headers, payload):
        assert 0 < len(payload["query"]) <= 400
        assert payload["query"].split()[-1] in {"long", "claim"}
        raise HTTPError(url, 400, "Bad Request", {}, None)

    provider = TavilySearchProvider(api_key="test", requester=reject)
    with pytest.raises(SearchRequestError, match="Tavily search returned HTTP 400"):
        provider.search("long claim " * 650, max_results=3)
