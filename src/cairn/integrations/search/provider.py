"""Provider-neutral public-web search and page extraction.

Only a configured provider endpoint is contacted. Model arguments never choose
a host, and the Tavily adapter returns cleaned text, so Cairn performs no
arbitrary URL fetch: no browser, no HTML parser and no private-network access.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, cast
from urllib.parse import urlsplit

import httpx2

#: A provider response above this size is treated as a failure, not parsed.
MAX_PROVIDER_RESPONSE_BYTES = 4 * 1024 * 1024
#: Hard ceiling for one extracted page, before per-call paging is applied.
MAX_PAGE_CONTENT_CHARS = 200_000
#: Provider-side result ceiling; the tool schema advertises the configured one.
MAX_RESULTS_HARD_LIMIT = 10


class SearchError(RuntimeError):
    """A sanitized provider failure.

    The code is model-facing. Raw exception text is never propagated because it
    may contain a URL, a response body or credential material.
    """

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


@dataclass(frozen=True, slots=True)
class SearchHit:
    title: str
    url: str
    snippet: str
    published_at: str = ""


@dataclass(frozen=True, slots=True)
class SearchResponse:
    query: str
    hits: tuple[SearchHit, ...]


@dataclass(frozen=True, slots=True)
class PageContent:
    url: str
    title: str
    content: str


class SearchProvider(Protocol):
    """The only two operations the tools need from a provider."""

    async def search(
        self,
        query: str,
        *,
        limit: int,
        time_range: str = "",
        site: str = "",
    ) -> SearchResponse: ...

    async def read(self, url: str) -> PageContent: ...


def _bounded_text(value: object, limit: int) -> str:
    if not isinstance(value, str):
        return ""
    return value.replace("\x00", "").strip()[:limit]


def public_http_url(value: object) -> str:
    """Return a bounded plain http(s) URL, or an empty string.

    This never resolves DNS or checks reachability. The provider owns fetching,
    so the server never connects to a model-supplied host.
    """
    if not isinstance(value, str) or not value or len(value) > 2048:
        return ""
    if "\x00" in value or any(character.isspace() for character in value):
        return ""
    try:
        parts = urlsplit(value)
    except ValueError:
        return ""
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        return ""
    if parts.username is not None or parts.password is not None:
        return ""
    return value


def _status_error(status: int) -> SearchError:
    if status in {401, 403}:
        return SearchError("unauthorized")
    if status == 429:
        return SearchError("rate_limited")
    if status >= 500:
        return SearchError("provider_unavailable")
    return SearchError("request_rejected")


class TavilyProvider:
    """Tavily search plus extract over one credential and two fixed endpoints."""

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str,
        timeout: float,
        transport: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("Tavily requires an API key")
        if not base_url.startswith(("http://", "https://")):
            raise ValueError("Tavily base_url must be an HTTP(S) URL")
        if not 1 <= timeout <= 120:
            raise ValueError("Tavily timeout must be in [1, 120] seconds")
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._transport = transport

    async def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Accept": "application/json",
        }
        try:
            async with httpx2.AsyncClient(
                base_url=self._base_url,
                headers=headers,
                timeout=httpx2.Timeout(self._timeout),
                trust_env=False,
                transport=self._transport,
            ) as client:
                response = await client.post(path, json=payload)
        except httpx2.TimeoutException:
            raise SearchError("timeout") from None
        except httpx2.RequestError:
            raise SearchError("network_error") from None
        if len(response.content) > MAX_PROVIDER_RESPONSE_BYTES:
            raise SearchError("response_too_large")
        if response.status_code >= 400:
            raise _status_error(response.status_code)
        try:
            data = response.json()
        except (ValueError, httpx2.DecodingError):
            raise SearchError("invalid_response") from None
        if not isinstance(data, dict):
            raise SearchError("invalid_response")
        return cast(dict[str, Any], data)

    async def search(
        self,
        query: str,
        *,
        limit: int,
        time_range: str = "",
        site: str = "",
    ) -> SearchResponse:
        payload: dict[str, Any] = {
            "query": query,
            "max_results": max(1, min(limit, MAX_RESULTS_HARD_LIMIT)),
            "search_depth": "basic",
            "include_answer": False,
            "include_raw_content": False,
        }
        if time_range:
            payload["time_range"] = time_range
        if site:
            payload["include_domains"] = [site]
        data = await self._post("/search", payload)
        raw_results = data.get("results")
        if not isinstance(raw_results, list):
            raise SearchError("invalid_response")
        hits: list[SearchHit] = []
        seen: set[str] = set()
        for item in raw_results:
            if not isinstance(item, dict):
                continue
            url = public_http_url(item.get("url"))
            if not url or url in seen:
                continue
            seen.add(url)
            title = _bounded_text(item.get("title"), 300) or url
            snippet = _bounded_text(item.get("content"), 800)
            published = _bounded_text(
                item.get("published_date") or item.get("publishedDate"),
                64,
            )
            hits.append(SearchHit(title, url, snippet, published))
            if len(hits) >= limit:
                break
        return SearchResponse(query=query, hits=tuple(hits))

    async def read(self, url: str) -> PageContent:
        data = await self._post("/extract", {"urls": [url]})
        raw_results = data.get("results")
        if isinstance(raw_results, list):
            for item in raw_results:
                if not isinstance(item, dict):
                    continue
                content = item.get("raw_content")
                if not isinstance(content, str) or not content.strip():
                    continue
                resolved = public_http_url(item.get("url")) or url
                title = _bounded_text(item.get("title"), 300) or (
                    urlsplit(resolved).hostname or resolved
                )
                return PageContent(
                    url=resolved,
                    title=title,
                    content=content[:MAX_PAGE_CONTENT_CHARS],
                )
        raise SearchError("extract_failed")
