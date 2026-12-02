"""Runtime and conversation writes reject cross-origin browser requests and
non-JSON bodies before they reach the service."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from starlette.testclient import TestClient

from cairn.interfaces.web.app import create_app
from cairn.interfaces.web.config import WebConfig

PASSPHRASE = "write-guard-passphrase"
TOKEN = "write-guard-token"
ORIGIN = "http://127.0.0.1:8777"
EVIL_ORIGIN = "http://127.0.0.1:9999"


class _Record:
    def __init__(self, values: dict[str, Any]) -> None:
        self._values = values

    def model_dump(self, mode: str = "python") -> dict[str, Any]:
        return dict(self._values)


def _app(tmp_path: Path) -> tuple[Any, Mock, Mock]:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    config = WebConfig(
        workspace=workspace,
        tasks_dir=tmp_path / "tasks",
        knowledge_dir=tmp_path / "knowledge",
        web_root=None,
        port=8777,
        auth_passphrase=PASSPHRASE,
    )
    runtime: Any = Mock()
    runtime.worker = None
    runtime.stopping = False
    runtime.submit.return_value = _Record({"task_id": "task-1", "status": "queued"})
    conversations: Any = Mock()
    conversations.worker = None
    conversations.stopping = False
    conversations.create_conversation.return_value = _Record(
        {"conversation_id": "conversation-1"}
    )
    reader: Any = SimpleNamespace(
        snapshot=lambda: {
            "version": 1,
            "sequence": 1,
            "generated_at_utc": "2026-01-01T00:00:00Z",
        }
    )
    app = create_app(
        config,
        reader=reader,
        runtime=runtime,
        conversations=conversations,
        runtime_token=TOKEN,
        knowledge_store=SimpleNamespace(),  # type: ignore[arg-type]
    )
    return app, runtime, conversations


def _signed_in(tmp_path: Path) -> tuple[TestClient, Mock, Mock]:
    app, runtime, conversations = _app(tmp_path)
    client = TestClient(app, base_url=ORIGIN)
    response = client.post(
        "/api/login",
        json={"username": "cairn", "auth_passphrase": PASSPHRASE},
    )
    assert response.status_code == 200
    return client, runtime, conversations


WRITE_REQUESTS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("/api/runtime/tasks", {"prompt": "run", "source": "web"}),
    (
        "/api/runtime/tasks/task-1/messages",
        {
            "prompt": "next",
            "source": "web",
            "request_id": "message-1",
            "expected_sequence": 0,
        },
    ),
    ("/api/runtime/tasks/task-1/cancel", {}),
    ("/api/runtime/tasks/task-1/continue", {}),
    ("/api/runtime/conversations", {"prompt": "chat", "source": "web"}),
    (
        "/api/runtime/conversations/conversation-1/messages",
        {"prompt": "chat", "source": "web", "request_id": "chat-1"},
    ),
    ("/api/runtime/conversations/conversation-1/rename", {"title": "renamed"}),
    ("/api/runtime/conversations/conversation-1/archive", {}),
    ("/api/runtime/conversations/conversation-1/delete", {}),
    (
        "/api/runtime/developments",
        {"prompt": "build", "source": "web", "request_id": "dev-1"},
    ),
    ("/api/runtime/runs/run-1/cancel", {}),
    ("/api/runtime/runs/run-1/steer", {"prompt": "new direction"}),
    ("/api/runtime/runs/run-1/reconcile", {}),
    (
        "/api/runtime/handoffs/run-1/review",
        {
            "request_id": "review-1",
            "action": "abandon",
            "expected_updated_at": "ignored",
            "note": "review",
        },
    ),
)


@pytest.mark.parametrize(("path", "payload"), WRITE_REQUESTS)
def test_cookie_write_requires_the_exact_origin(
    tmp_path: Path, path: str, payload: dict[str, Any]
) -> None:
    client, runtime, conversations = _signed_in(tmp_path)

    response = client.post(path, json=payload, headers={"Origin": EVIL_ORIGIN})

    assert response.status_code == 403
    assert response.json() == {"error": "invalid_origin"}
    assert runtime.mock_calls == []
    assert conversations.mock_calls == []


def test_cookie_write_without_origin_is_rejected(tmp_path: Path) -> None:
    client, runtime, _ = _signed_in(tmp_path)

    response = client.post(
        "/api/runtime/tasks", json={"prompt": "run", "source": "web"}
    )

    assert response.status_code == 403
    assert runtime.mock_calls == []


def test_same_origin_write_still_reaches_the_service(tmp_path: Path) -> None:
    client, runtime, _ = _signed_in(tmp_path)

    response = client.post(
        "/api/runtime/tasks",
        json={"prompt": "run", "source": "web"},
        headers={"Origin": ORIGIN},
    )

    assert response.status_code == 200
    runtime.submit.assert_called_once()


def test_bearer_write_still_reaches_the_service_without_an_origin(
    tmp_path: Path,
) -> None:
    client, runtime, _ = _signed_in(tmp_path)

    response = client.post(
        "/api/runtime/tasks",
        json={"prompt": "run", "source": "web"},
        headers={"Authorization": f"Bearer {TOKEN}"},
    )

    assert response.status_code == 200
    runtime.submit.assert_called_once()


def test_json_content_type_with_charset_is_accepted(tmp_path: Path) -> None:
    client, runtime, _ = _signed_in(tmp_path)

    response = client.post(
        "/api/runtime/tasks",
        content=json.dumps({"prompt": "run", "source": "web"}),
        headers={"Origin": ORIGIN, "content-type": "application/json; charset=utf-8"},
    )

    assert response.status_code == 200
    runtime.submit.assert_called_once()


@pytest.mark.parametrize(
    "path",
    ["/api/runtime/tasks", "/api/runtime/conversations"],
)
def test_write_body_must_be_json(tmp_path: Path, path: str) -> None:
    client, runtime, conversations = _signed_in(tmp_path)
    payload: dict[str, Any] = {"prompt": "run", "source": "web"}
    if path.endswith("conversations"):
        payload["request_id"] = "chat-1"

    response = client.post(
        path,
        content=json.dumps(payload),
        headers={"Origin": ORIGIN, "content-type": "text/plain;charset=UTF-8"},
    )

    assert response.status_code == 415
    assert response.json() == {"error": "unsupported_media_type"}
    assert runtime.mock_calls == []
    assert conversations.mock_calls == []
