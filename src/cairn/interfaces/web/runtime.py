"""HTTP task routes; these never construct an Agent or open a writer Store."""

from __future__ import annotations

import asyncio
import json
from contextlib import suppress
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import BaseRoute, Route, WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect

from cairn.agent.session.models import Revision
from cairn.development.catalogue import RuntimeSource
from cairn.development.service import (
    TaskBusy,
    TaskNeedsRecovery,
    TaskNotContinuable,
    TaskRecoveryRequired,
    TaskService,
    TaskSubmissionForbidden,
)
from cairn.interfaces.web.auth import operator_request
from cairn.shared.lifecycle import settle_owned


class InputMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prompt: str = Field(min_length=1, max_length=32000)
    source: RuntimeSource
    delivery_recipient: str | None = Field(default=None, min_length=1, max_length=256)
    delivery_account: str | None = Field(default=None, min_length=1, max_length=256)
    request_id: str | None = Field(default=None, max_length=200)


class Submission(InputMessage):
    mode: Literal["conversation", "development"] = "conversation"
    conversation_key: str | None = Field(default=None, max_length=200)


class MessageSubmission(InputMessage):
    request_id: str = Field(min_length=1, max_length=200)
    expected_sequence: int = Field(ge=0)


class RecoveryReview(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    expected_sequence: int = Field(ge=0)
    revision: Revision
    action: Literal["abandon_without_replay", "acknowledge_checkpoint"]
    reviewed_effects: Literal[True]
    note: str = Field(min_length=1, max_length=1024)


class UnsupportedMediaType(ValueError):
    """The request body is not the JSON media type these routes accept."""


async def request_body(request: Request) -> Any:
    content_type = (
        request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    )
    if content_type != "application/json":
        raise UnsupportedMediaType("Runtime requests must use application/json")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > 256 * 1024:
            raise ValueError("Runtime request exceeds the bounded UTF-8 payload")
        body.extend(chunk)
    return json.loads(body)


def task_routes(
    service: TaskService, workspace: Path, runtime_token: str | None
) -> list[BaseRoute]:
    expected_workspace = str(workspace.resolve())

    async def identity(_request: Request) -> JSONResponse:
        return JSONResponse(
            {"workspace": expected_workspace}, headers={"Cache-Control": "no-store"}
        )

    async def handle(request: Request) -> JSONResponse:
        if request.method not in {"GET", "HEAD", "OPTIONS"} and not operator_request(
            request, runtime_token
        ):
            return JSONResponse({"error": "invalid_origin"}, 403)
        try:
            requested = request.headers.get("X-Cairn-Workspace")
            if requested is not None and requested != workspace.resolve().as_uri():
                return JSONResponse({"error": "workspace_mismatch"}, 409)
            task_id = request.path_params.get("task_id")
            action = request.path_params.get("action")
            result: Any
            if request.method == "POST" and task_id is None:
                body = Submission.model_validate(await request_body(request))
                result = service.submit(
                    body.prompt,
                    body.source,
                    body.request_id,
                    mode=body.mode,
                    conversation_key=body.conversation_key,
                    delivery_recipient=body.delivery_recipient,
                    delivery_account=body.delivery_account,
                ).model_dump(mode="json")
            elif request.method == "POST":
                assert isinstance(task_id, str)
                if action == "messages":
                    message = MessageSubmission.model_validate(
                        await request_body(request)
                    )
                    result = service.message(
                        task_id,
                        message.prompt,
                        message.source,
                        message.request_id,
                        message.expected_sequence,
                        delivery_recipient=message.delivery_recipient,
                        delivery_account=message.delivery_account,
                    ).model_dump(mode="json")
                elif action == "cancel":
                    result = (await service.cancel(task_id)).model_dump(mode="json")
                elif action == "reconcile":
                    body_review = RecoveryReview.model_validate(
                        await request_body(request)
                    )
                    result = service.reconcile(
                        task_id, body_review.model_dump()
                    ).model_dump(mode="json")
                elif action == "continue":
                    result = service.continue_task(task_id).model_dump(mode="json")
                else:
                    return JSONResponse({"error": "unknown_action"}, 404)
            elif task_id is None:
                result = [task.model_dump(mode="json") for task in service.list_tasks()]
            elif action == "events":
                after = int(request.query_params.get("after", "0"))
                events = (
                    await service.follow(task_id, after)
                    if request.query_params.get("wait") == "1"
                    else service.events(task_id, after)
                )
                result = {
                    "events": [event.model_dump(mode="json") for event in events],
                    "cursor": events[-1].sequence if events else after,
                }
            elif action == "recovery":
                result = service.recovery(task_id)
            elif action == "history":
                result = (
                    service.history_reader(service.inspect(task_id))
                    if service.history_reader
                    else []
                )
            else:
                result = service.inspect(task_id).model_dump(mode="json")
            return JSONResponse(result, headers={"Cache-Control": "no-store"})
        except UnsupportedMediaType:
            return JSONResponse({"error": "unsupported_media_type"}, 415)
        except KeyError:
            return JSONResponse({"error": "task_not_found"}, 404)
        except TaskBusy as error:
            return JSONResponse({"error": "task_busy", "message": str(error)}, 409)
        except TaskRecoveryRequired as error:
            return JSONResponse(
                {"error": "task_recovery_required", "message": str(error)}, 409
            )
        except TaskNotContinuable as error:
            return JSONResponse(
                {"error": "task_not_continuable", "message": str(error)}, 409
            )
        except TaskSubmissionForbidden as error:
            return JSONResponse(
                {"error": "task_submission_forbidden", "message": str(error)}, 403
            )
        except (ValueError, ValidationError, TaskNeedsRecovery):
            return JSONResponse({"error": "invalid_request_or_unsafe_continue"}, 409)
        except asyncio.QueueFull:
            return JSONResponse({"error": "runtime_queue_full"}, 429)
        except RuntimeError:
            return JSONResponse({"error": "runtime_unavailable"}, 503)

    async def stream(websocket: WebSocket) -> None:
        task_id = websocket.path_params["task_id"]
        receiving: asyncio.Task[Any] | None = None
        pending: asyncio.Task[Any] | None = None
        try:
            requested = websocket.headers.get("X-Cairn-Workspace")
            if requested is not None and requested != workspace.resolve().as_uri():
                await websocket.close(code=1008)
                return
            cursor = int(websocket.query_params.get("after", "0"))
            service.events(task_id, cursor)
            async with service.subscribe(task_id) as queue:
                await websocket.accept()

                async def disconnect() -> None:
                    while True:
                        message = await websocket.receive()
                        if message["type"] == "websocket.disconnect":
                            return

                receiving = asyncio.create_task(disconnect())
                # Subscribe before replay, then deduplicate durable queue entries.
                while batch := service.events(task_id, cursor):
                    for event in batch:
                        await asyncio.wait_for(
                            websocket.send_json(
                                {
                                    "type": "event",
                                    "event": event.model_dump(mode="json"),
                                }
                            ),
                            5,
                        )
                        cursor = event.sequence
                await websocket.send_json({"type": "ready", "cursor": cursor})
                while True:
                    pending = asyncio.create_task(queue.get())
                    done, _ = await asyncio.wait(
                        (pending, receiving), return_when=asyncio.FIRST_COMPLETED
                    )
                    if receiving in done:
                        receiving.result()
                        return
                    message = pending.result()
                    if message["type"] == "event":
                        seq = message["event"]["sequence"]
                        if seq <= cursor:
                            continue
                        cursor = seq
                    await asyncio.wait_for(websocket.send_json(message), 5)
                    if message["type"] in {"resync", "shutdown"}:
                        await websocket.close(code=1013)
                        return
        except (ValueError, KeyError, RuntimeError, WebSocketDisconnect, TimeoutError):
            return
        finally:
            await settle_owned(
                *(task for task in (receiving, pending) if task is not None)
            )
            with suppress(RuntimeError, WebSocketDisconnect):
                await websocket.close()

    return [
        Route("/api/runtime/workspace", identity, methods=["GET"]),
        WebSocketRoute("/api/runtime/tasks/{task_id}/stream", stream),
        Route("/api/runtime/tasks", handle, methods=["GET", "POST"]),
        Route("/api/runtime/tasks/{task_id}", handle, methods=["GET"]),
        Route("/api/runtime/tasks/{task_id}/{action}", handle, methods=["GET", "POST"]),
    ]
