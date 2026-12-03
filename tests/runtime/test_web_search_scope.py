"""Public search is the only host tool a non-owner channel sender may use."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

from cairn.agent.tools.registry import ToolRegistry
from cairn.development.catalogue import ChannelPrincipal, RuntimeTask
from cairn.development.execution.runtime import apply_channel_tool_scope


class DummyTool:
    description = "test tool"

    def __init__(self, name: str) -> None:
        self.name = name

    def schema(self) -> dict[str, Any]:
        return {"type": "function", "function": {"name": self.name}}

    def validate(self, arguments: dict[str, Any]) -> None:
        return None

    async def execute(self, arguments: dict[str, Any], *, context: Any = None) -> Any:
        raise AssertionError("not executed")


def _agent(names: tuple[str, ...]) -> tuple[Any, ToolRegistry]:
    registry = ToolRegistry()
    for name in names:
        registry.register_tool(DummyTool(name))
    return SimpleNamespace(tools=registry), registry


def _principal(role: str) -> ChannelPrincipal:
    return ChannelPrincipal(
        connection_id="connection-1",
        platform="wechat",
        sender_id="sender-1",
        role=cast(Any, role),
        conversation_binding="binding-1",
    )


def test_non_owner_channel_sender_keeps_only_public_search() -> None:
    agent, registry = _agent(("web_search", "web_read", "bash", "read_file", "grep"))
    task = cast(RuntimeTask, SimpleNamespace(channel_principal=_principal("allowed")))
    apply_channel_tool_scope(agent, task)
    assert set(registry.tools) == {"web_search", "web_read"}


def test_owner_channel_sender_keeps_every_tool() -> None:
    agent, registry = _agent(("web_search", "web_read", "bash", "read_file"))
    task = cast(RuntimeTask, SimpleNamespace(channel_principal=_principal("owner")))
    apply_channel_tool_scope(agent, task)
    assert set(registry.tools) == {"web_search", "web_read", "bash", "read_file"}
