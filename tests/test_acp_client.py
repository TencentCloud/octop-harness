"""ACPHostedClient: streamed text, permission requests, mode tracking, extensions."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from acp import RequestError
from acp.schema import AgentMessageChunk, ConfigOptionUpdate, CurrentModeUpdate, TextContentBlock

from octop_harness.acp.client import ACPHostedClient
from octop_harness.acp.models import ACPRunnerConfig

_OPTIONS = [
    {"optionId": "allow-once", "name": "Allow once", "kind": "allow_once"},
    {"optionId": "allow-always", "name": "Always allow", "kind": "allow_always"},
    {"optionId": "reject-once", "name": "Reject", "kind": "reject_once"},
]


def _client(cwd: Path) -> tuple[ACPHostedClient, list[dict[str, Any]]]:
    client = ACPHostedClient(runner_name="fake", runner_config=ACPRunnerConfig(command="fake"), cwd=str(cwd))
    events: list[dict[str, Any]] = []

    async def on_message(payload: dict[str, Any], _is_last: bool) -> None:
        events.append(payload)

    client.start_prompt(on_message)
    return client, events


def _ask(client: ACPHostedClient, tool_call: dict[str, Any]) -> asyncio.Task[Any]:
    return asyncio.create_task(client.request_permission(list(_OPTIONS), "sess", tool_call))


async def test_text_chunks_are_appended_as_deltas(tmp_path: Path) -> None:
    client, events = _client(tmp_path)
    for text in ("ha", "ha", "1", "10"):
        await client.session_update("sess", AgentMessageChunk(content=TextContentBlock(type="text", text=text)))
    assert [event["text"] for event in events] == ["ha", "ha", "1", "10"]
    finished = await client.finish_prompt()
    assert finished is not None and finished["text"] == "haha110"


async def test_overlapping_requests_keep_their_own_futures(tmp_path: Path) -> None:
    client, _events = _client(tmp_path)
    first = _ask(client, {"toolCallId": "call-a", "title": "Read README"})
    second = _ask(client, {"toolCallId": "call-b", "title": "Run deploy"})
    await asyncio.sleep(0)

    assert [item.tool_call_id for item in client.pending_permissions] == ["call-a", "call-b"]
    assert client.pending_permission is not None and client.pending_permission.summary == "Read README"

    # The answer names the later request; the earlier one keeps waiting.
    client.resolve_permission("allow-once", "call-b")
    answered = await asyncio.wait_for(second, timeout=1)
    assert answered.outcome.option_id == "allow-once"
    assert not first.done()
    assert client.pending_permission is not None and client.pending_permission.tool_call_id == "call-a"

    # Without an id the oldest waiting request is answered.
    client.resolve_permission("reject-once")
    assert (await asyncio.wait_for(first, timeout=1)).outcome.option_id == "reject-once"
    assert client.pending_permission is None
    assert client._permission_future is None


async def test_requests_without_an_id_or_with_a_reused_id_stay_apart(tmp_path: Path) -> None:
    client, _events = _client(tmp_path)
    tasks = [
        _ask(client, {"title": "one"}),
        _ask(client, {"title": "two"}),
        _ask(client, {"toolCallId": "same", "title": "three"}),
        _ask(client, {"toolCallId": "same", "title": "four"}),
    ]
    await asyncio.sleep(0)
    ids = [item.tool_call_id for item in client.pending_permissions]
    assert len(set(ids)) == 4
    assert client.cancel_pending_permissions() == 4
    for task in tasks:
        assert (await asyncio.wait_for(task, timeout=1)).outcome.outcome == "cancelled"
    assert client.pending_permissions == []


async def test_unknown_option_or_request_is_rejected(tmp_path: Path) -> None:
    client, _events = _client(tmp_path)
    task = _ask(client, {"toolCallId": "call-a", "title": "Read"})
    await asyncio.sleep(0)
    with pytest.raises(ValueError, match="exact selected permission option id"):
        client.resolve_permission("made-up")
    with pytest.raises(ValueError, match="No pending"):
        client.resolve_permission("allow-once", "call-z")
    assert client.pending_permission is not None
    client.cancel_permission("call-a")
    assert (await asyncio.wait_for(task, timeout=1)).outcome.outcome == "cancelled"


async def test_host_serializing_wrapper_still_works(tmp_path: Path) -> None:
    """The Octop host wraps ``request_permission`` in a per-client lock; keep that working."""

    class Serialized(ACPHostedClient):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self._gate = asyncio.Lock()

        async def request_permission(self, options: list[Any], session_id: str, tool_call: Any, **kwargs: Any) -> Any:
            async with self._gate:
                return await super().request_permission(options, session_id, tool_call, **kwargs)

    client = Serialized(runner_name="fake", runner_config=ACPRunnerConfig(command="fake"), cwd=str(tmp_path))

    async def on_message(_payload: dict[str, Any], _is_last: bool) -> None:
        return None

    client.start_prompt(on_message)
    first = _ask(client, {"title": "Web search: one", "kind": "fetch"})
    await asyncio.sleep(0)
    second = _ask(client, {"title": "Web search: two", "kind": "fetch"})
    await asyncio.sleep(0)
    assert client.pending_permission is not None and client.pending_permission.summary == "Web search: one"

    client.resolve_permission("allow-once")
    assert (await asyncio.wait_for(first, timeout=1)).outcome.option_id == "allow-once"
    await asyncio.sleep(0)
    assert not second.done()
    assert client.pending_permission is not None and client.pending_permission.summary == "Web search: two"
    client.resolve_permission("allow-once")
    assert (await asyncio.wait_for(second, timeout=1)).outcome.option_id == "allow-once"


async def test_unattended_mode_allows_once(tmp_path: Path) -> None:
    client, events = _client(tmp_path)
    client.set_permission_mode("yolo")
    response = await client.request_permission(list(_OPTIONS), "sess", {"toolCallId": "c1", "title": "Edit a.py"})
    assert response.outcome.option_id == "allow-once"
    assert client.pending_permission is None
    assert events == []


@pytest.mark.parametrize("mode", ["ask", "yolo"])
async def test_blocked_request_is_reported_then_cancelled(tmp_path: Path, mode: str) -> None:
    client, events = _client(tmp_path)
    client.set_permission_mode(mode)
    outside = tmp_path.parent / "elsewhere" / "secret.txt"
    response = await asyncio.wait_for(
        client.request_permission(
            list(_OPTIONS),
            "sess",
            {"toolCallId": "c1", "title": "Edit secret.txt", "locations": [{"path": str(outside)}]},
        ),
        timeout=1,
    )
    assert response.outcome.outcome == "cancelled"
    assert client.pending_permission is None
    assert [(event["type"], event.get("blocked")) for event in events] == [("permission_request", True)]
    assert events[0]["title"] == "Edit secret.txt"


async def test_start_prompt_releases_a_leftover_request(tmp_path: Path) -> None:
    client, _events = _client(tmp_path)
    task = _ask(client, {"toolCallId": "call-a", "title": "Read"})
    await asyncio.sleep(0)

    async def on_message(_payload: dict[str, Any], _is_last: bool) -> None:
        return None

    client.start_prompt(on_message)
    assert (await asyncio.wait_for(task, timeout=1)).outcome.outcome == "cancelled"
    assert client.pending_permission is None


async def test_mode_reported_by_the_agent_is_remembered(tmp_path: Path) -> None:
    client, _events = _client(tmp_path)
    await client.session_update("sess", CurrentModeUpdate(current_mode_id="plan"))
    assert client.current_mode_id == "plan"
    update = ConfigOptionUpdate.model_validate(
        {
            "sessionUpdate": "config_option_update",
            "configOptions": [
                {
                    "id": "mode",
                    "name": "Mode",
                    "type": "select",
                    "category": "mode",
                    "currentValue": "code",
                    "options": [{"value": "plan", "name": "Plan"}, {"value": "code", "name": "Code"}],
                }
            ],
        }
    )
    await client.session_update("sess", update)
    assert client.current_mode_id == "code"


async def test_unknown_extensions(tmp_path: Path) -> None:
    client, events = _client(tmp_path)
    assert await client.ext_notification("vendor/progress", {"step": 1}) is None
    assert events == []
    with pytest.raises(RequestError) as raised:
        await client.ext_method("vendor/query", {})
    assert raised.value.code == -32601
