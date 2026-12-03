import asyncio
import json
from typing import Any

import httpx2
import pytest

from cairn.agent.tools.base import InvalidArguments, ToolExecutionContext
from cairn.integrations.search import SearchOptions, build_search_tools
from cairn.integrations.search.provider import (
    PageContent,
    SearchError,
    SearchHit,
    SearchResponse,
    TavilyProvider,
)
from cairn.integrations.search.tools import SearchCache


class FakeProvider:
    def __init__(
        self,
        *,
        hits: tuple[SearchHit, ...] = (),
        page: PageContent | None = None,
        error: str = "",
    ) -> None:
        self.hits = hits
        self.page = page or PageContent(
            url="https://example.com/a",
            title="Example",
            content="abcdefghij",
        )
        self.error = error
        self.search_calls: list[tuple[str, int, str, str]] = []
        self.read_calls: list[str] = []

    async def search(
        self,
        query: str,
        *,
        limit: int,
        time_range: str = "",
        site: str = "",
    ) -> SearchResponse:
        self.search_calls.append((query, limit, time_range, site))
        if self.error:
            raise SearchError(self.error)
        return SearchResponse(query=query, hits=self.hits[:limit])

    async def read(self, url: str) -> PageContent:
        self.read_calls.append(url)
        if self.error:
            raise SearchError(self.error)
        return self.page


def _tools(
    provider: FakeProvider, **options: Any
) -> tuple[dict[str, Any], FakeProvider]:
    tools = build_search_tools(
        SearchOptions(api_key="test-key", **options), provider=provider
    )
    return {tool.name: tool for tool in tools}, provider


def _payload(result: Any) -> dict[str, Any]:
    data = result.stdout if result.exit_code == 0 else result.stderr
    payload = json.loads(data)
    assert isinstance(payload, dict)
    return payload


def test_search_returns_bounded_citable_results() -> None:
    hits = (
        SearchHit("First", "https://example.com/1", "one", "2026-01-02"),
        SearchHit("Second", "https://example.com/2", "two"),
    )
    tools, provider = _tools(FakeProvider(hits=hits))
    result = asyncio.run(
        tools["web_search"].execute({"query": "cairn"}, context=ToolExecutionContext())
    )
    assert result.exit_code == 0
    payload = _payload(result)
    assert payload["status"] == "ok"
    assert payload["untrusted_reference"] is True
    assert payload["results"] == [
        {
            "title": "First",
            "url": "https://example.com/1",
            "snippet": "one",
            "published_at": "2026-01-02",
        },
        {"title": "Second", "url": "https://example.com/2", "snippet": "two"},
    ]
    assert provider.search_calls == [("cairn", 5, "", "")]


def test_search_reports_empty_separately_from_failure() -> None:
    tools, _ = _tools(FakeProvider(hits=()))
    result = asyncio.run(tools["web_search"].execute({"query": "no match"}))
    assert result.exit_code == 0
    assert _payload(result)["status"] == "empty"


def test_provider_failure_is_sanitized_and_does_not_claim_empty() -> None:
    tools, _ = _tools(FakeProvider(error="rate_limited"))
    result = asyncio.run(tools["web_search"].execute({"query": "q"}))
    assert result.exit_code == 1
    assert result.stdout == ""
    payload = _payload(result)
    assert payload == {
        "status": "unavailable",
        "error": "rate_limited",
        "untrusted_reference": True,
    }


def test_search_validation_bounds_query_limit_time_and_site() -> None:
    tools, _ = _tools(FakeProvider())
    search = tools["web_search"]
    for arguments in (
        {},
        {"query": "   "},
        {"query": "x" * 501},
        {"query": "q", "limit": 0},
        {"query": "q", "limit": 11},
        {"query": "q", "time_range": "hour"},
        {"query": "q", "site": "https://example.com"},
        {"query": "q", "extra": True},
    ):
        with pytest.raises(InvalidArguments):
            search.validate(arguments)


def test_read_pages_through_one_cached_extraction() -> None:
    page = PageContent("https://example.com/long", "Long", "x" * 1_500)
    tools, provider = _tools(FakeProvider(page=page), max_read_chars=1_000)
    read = tools["web_read"]
    first = asyncio.run(read.execute({"url": page.url}))
    payload = _payload(first)
    assert payload["content"] == "x" * 1_000
    assert payload["total_chars"] == 1_500
    assert payload["truncated"] is True
    assert payload["next_offset"] == 1_000

    second = asyncio.run(
        read.execute({"url": page.url, "offset": payload["next_offset"]})
    )
    assert _payload(second)["content"] == "x" * 500
    assert _payload(second)["truncated"] is False
    assert provider.read_calls == [page.url]


def test_read_rejects_non_public_urls_and_bad_paging() -> None:
    tools, _ = _tools(FakeProvider())
    read = tools["web_read"]
    for arguments in (
        {},
        {"url": "file:///etc/passwd"},
        {"url": "https://user@example.com/a"},
        {"url": "https://example.com/a", "offset": -1},
        {"url": "https://example.com/a", "max_chars": 100},
        {"url": "https://example.com/a", "extra": True},
    ):
        with pytest.raises(InvalidArguments):
            read.validate(arguments)


def test_search_results_are_cached_by_arguments() -> None:
    tools, provider = _tools(
        FakeProvider(hits=(SearchHit("A", "https://a.example", ""),))
    )
    search = tools["web_search"]
    asyncio.run(search.execute({"query": "same", "site": "example.com"}))
    asyncio.run(search.execute({"query": "same", "site": "example.com"}))
    asyncio.run(search.execute({"query": "different", "site": "example.com"}))
    assert len(provider.search_calls) == 2


def test_one_budget_is_shared_and_resets_with_the_turn() -> None:
    tools, _ = _tools(FakeProvider(), max_calls_per_turn=2)
    search, read = tools["web_search"], tools["web_read"]
    turn = ToolExecutionContext(trusted_message_id="message-1")
    assert asyncio.run(search.execute({"query": "one"}, context=turn)).exit_code == 0
    assert (
        asyncio.run(
            read.execute({"url": "https://example.com/a"}, context=turn)
        ).exit_code
        == 0
    )
    limited = asyncio.run(search.execute({"query": "two"}, context=turn))
    assert limited.exit_code == 1
    assert _payload(limited)["status"] == "limited"

    next_turn = ToolExecutionContext(trusted_message_id="message-2")
    assert (
        asyncio.run(search.execute({"query": "two"}, context=next_turn)).exit_code == 0
    )


def test_cache_expires_with_its_clock() -> None:
    now = [0.0]
    cache = SearchCache(10, clock=lambda: now[0])
    cache.put(("search", "q"), {"status": "ok"})
    assert cache.get(("search", "q")) == {"status": "ok"}
    now[0] = 10.0
    assert cache.get(("search", "q")) is None


def test_tavily_adapter_maps_search_and_drops_unusable_urls() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/search"
        assert request.headers["Authorization"] == "Bearer test-key"
        body = json.loads(request.content)
        assert body["max_results"] == 3
        return httpx2.Response(
            200,
            json={
                "results": [
                    {
                        "title": "Good",
                        "url": "https://example.com/good",
                        "content": "snippet",
                        "published_date": "2026-01-02",
                    },
                    {"title": "Script", "url": "javascript:alert(1)"},
                    {"title": "Duplicate", "url": "https://example.com/good"},
                ]
            },
        )

    provider = TavilyProvider(
        "test-key",
        base_url="https://api.tavily.com",
        timeout=5,
        transport=httpx2.MockTransport(handler),
    )
    response = asyncio.run(provider.search("q", limit=3))
    assert response.hits == (
        SearchHit("Good", "https://example.com/good", "snippet", "2026-01-02"),
    )


def test_tavily_adapter_maps_auth_and_extract_failures_to_codes() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/search":
            return httpx2.Response(401, json={"detail": "bad key test-key"})
        return httpx2.Response(200, json={"results": [{"url": "https://e.example"}]})

    provider = TavilyProvider(
        "test-key",
        base_url="https://api.tavily.com",
        timeout=5,
        transport=httpx2.MockTransport(handler),
    )
    with pytest.raises(SearchError) as unauthorized:
        asyncio.run(provider.search("q", limit=1))
    assert unauthorized.value.code == "unauthorized"
    assert "test-key" not in str(unauthorized.value)

    with pytest.raises(SearchError) as extract:
        asyncio.run(provider.read("https://example.com/a"))
    assert extract.value.code == "extract_failed"
