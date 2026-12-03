"""Completed Web conversations attach public web citations to their reply."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import httpx
import pytest

from cairn.agent.budget import RunBudget
from cairn.agent.models.messages import LLMResponse, LLMUsage, Message, ToolCall
from cairn.agent.models.offline import OfflineDevelopmentModel
from cairn.integrations.search import build_search_tools
from cairn.integrations.search.provider import PageContent, SearchHit, SearchResponse
from cairn.server import bootstrap
from cairn.server.bootstrap import runtime_app
from cairn.server.client import RuntimeClient
from cairn.server.config import SearchConfig
from tests.support.git import initialize_repository
from tests.support.pg import database_for

TOKEN = "test-token"
USAGE = LLMUsage(input_tokens=5, output_tokens=5)


class SearchModel(OfflineDevelopmentModel):
    def __init__(self) -> None:
        self.turns: list[set[str]] = []

    async def generate(
        self, messages: list[Message], tools: list[dict[str, Any]] | None = None
    ) -> LLMResponse:
        self.turns.append({item["function"]["name"] for item in tools or ()})
        completed = sum(1 for message in messages if message.role == "tool")
        if not completed:
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="search-1",
                        name="web_search",
                        arguments={"query": "cairn release notes"},
                    )
                ],
                usage=USAGE,
            )
        return LLMResponse(
            content="See the release notes at https://example.com/notes.",
            usage=USAGE,
        )


class FakeProvider:
    async def search(
        self,
        query: str,
        *,
        limit: int,
        time_range: str = "",
        site: str = "",
    ) -> SearchResponse:
        return SearchResponse(
            query=query,
            hits=(
                SearchHit(
                    "Release notes",
                    "https://example.com/notes",
                    "What changed",
                ),
            ),
        )

    async def read(self, url: str) -> PageContent:
        raise AssertionError("web_read is not used in this scenario")


def test_enabled_search_without_key_starts_without_web_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        source = tmp_path / "source"
        source.mkdir()
        initialize_repository(source)
        state = tmp_path / "state"
        monkeypatch.delenv("TAVILY_API_KEY", raising=False)
        app = runtime_app(
            source,
            state,
            tmp_path / "worktrees",
            budget=RunBudget(8),
            token=TOKEN,
            database=database_for(state),
            search=SearchConfig(enabled=True),
        )
        assert app.state.controls.search_tools == ()
        async with app.router.lifespan_context(app):
            pass

    asyncio.run(scenario())


def test_completed_web_reply_carries_web_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        source = tmp_path / "source"
        source.mkdir()
        initialize_repository(source)
        state = tmp_path / "state"
        monkeypatch.setenv("TAVILY_API_KEY", "test-key")
        calls: list[Any] = []

        def build(options: Any) -> tuple[Any, ...]:
            calls.append(options)
            return build_search_tools(options, provider=FakeProvider())

        monkeypatch.setattr(bootstrap, "build_search_tools", build)
        app = runtime_app(
            source,
            state,
            tmp_path / "worktrees",
            budget=RunBudget(8),
            token=TOKEN,
            database=database_for(state),
            search=SearchConfig(enabled=True),
        )
        model = SearchModel()
        app.state.execution.llm_factory = lambda: model
        async with app.router.lifespan_context(app):
            api = RuntimeClient(
                "http://127.0.0.1:8777",
                TOKEN,
                transport=httpx.ASGITransport(app=app),
            )
            conversation = await api.create_conversation("web sources", source="web")
            run = await api.send_conversation(
                conversation["conversation_id"],
                "What changed?",
                source="web",
                request_id="web-sources",
            )
            await asyncio.wait_for(app.state.conversations.queue.join(), 30)
            result = await api.get_run(run["run_id"])
            assert result["status"] == "completed", result
            assert calls, "search tools were never built"
            assert "web_search" in model.turns[0]

            headers = {"Authorization": "Bearer " + TOKEN}
            async with httpx.AsyncClient(
                base_url="http://127.0.0.1:8777",
                transport=httpx.ASGITransport(app=app),
                headers=headers,
            ) as browser:
                path = (
                    "/api/runtime/conversations/"
                    f"{conversation['conversation_id']}/history"
                )
                plain = (await browser.get(path)).raise_for_status().json()
                assert all("web" not in message for message in plain)
                displayed = (
                    (await browser.get(path, params={"include": "sources"}))
                    .raise_for_status()
                    .json()
                )

            reply = next(message for message in displayed if "web" in message)
            assert reply["role"] == "assistant"
            assert reply["content"] == result["result"]
            card = reply["web"]
            assert card["run_id"] == run["run_id"]
            assert card["sources"] == [
                {
                    "url": "https://example.com/notes",
                    "title": "Release notes",
                    "snippet": "What changed",
                }
            ]

    asyncio.run(scenario())
