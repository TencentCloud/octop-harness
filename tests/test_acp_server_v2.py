"""tests/test_acp_server_v2.py — ACP protocol v2 inbound agent."""

from __future__ import annotations

import asyncio
import json
import socket
from pathlib import Path
from typing import Any

import pytest
from acp.exceptions import RequestError
from acp.experimental.negotiation import AgentProtocolRouter
from acp.experimental.v2 import schema

from octop_harness.acp.server import (
    ACP_EXPERT_CATEGORY,
    ACP_EXPERT_CONFIG_ID,
    ACPExpertOption,
    build_harness_acp_agent,
)
from octop_harness.acp.server_v2 import _IdempotentPrompt, build_harness_acp_v2_agent
from octop_harness.acp.session_store import ACPSessionStore


class _Conn:
    def __init__(self) -> None:
        self.updates: list[tuple[str, Any]] = []

    async def session_update(self, session_id: str, update: Any, **_kwargs: Any) -> None:
        self.updates.append((session_id, update))

    def kinds(self) -> list[str]:
        return [str(getattr(update, "session_update", type(update).__name__)) for _sid, update in self.updates]


def _cwd(tmp_path: Path) -> str:
    return str(tmp_path)


async def _wait_idle(agent: Any, session_id: str) -> None:
    session = agent._sessions[session_id]
    task = session.turn_task
    if task is not None:
        await task
    for _ in range(50):
        if session.state == "idle" and (session.turn_task is None or session.turn_task.done()) and not session.held:
            return
        await asyncio.sleep(0.01)
        task = session.turn_task
        if task is not None and not task.done():
            await task
    raise AssertionError(f"session {session_id} did not become idle")


@pytest.mark.asyncio
async def test_v2_initialize_advertises_session_baseline_only() -> None:
    agent = build_harness_acp_v2_agent(object(), agent_id="main")
    result = await agent.initialize(
        protocol_version=2,
        info=schema.Implementation(name="client", version="1.0.0"),
    )
    assert result.protocol_version == 2
    assert result.info.name == "octop"
    assert result.info.version
    assert result.capabilities is not None
    assert result.capabilities.session is not None
    assert result.capabilities.session.prompt is None
    assert result.capabilities.session.mcp is None
    assert result.capabilities.session.delete is None
    assert result.auth_methods == []

    with pytest.raises(RequestError) as excinfo:
        await agent.initialize(
            protocol_version=1,
            info=schema.Implementation(name="client", version="1.0.0"),
        )
    assert excinfo.value.code == -32022
    assert excinfo.value.data == {"requested": 1, "supported": [2]}


@pytest.mark.asyncio
async def test_v2_new_session_rejects_relative_cwd(tmp_path: Path) -> None:
    agent = build_harness_acp_v2_agent(object(), agent_id="main")
    with pytest.raises(RequestError) as excinfo:
        await agent.new_session(cwd="relative/project")
    assert excinfo.value.code == -32602
    created = await agent.new_session(cwd=_cwd(tmp_path))
    assert created.session_id
    assert created.config_options is None

    missing = tmp_path / "missing"
    with pytest.raises(RequestError) as gone:
        await agent.new_session(cwd=str(missing))
    assert gone.value.code == -32602
    assert gone.value.data["reason"] == "the directory does not exist"


@pytest.mark.asyncio
async def test_v2_supplied_system_prompt_is_rejected(tmp_path: Path) -> None:
    agent = build_harness_acp_v2_agent(object(), agent_id="main")
    prompt = {"mode": "append", "content": [{"type": "text", "text": "be brief"}]}
    with pytest.raises(RequestError) as created:
        await agent.new_session(cwd=_cwd(tmp_path), system_prompt=prompt)
    assert created.value.code == -32602
    assert agent._sessions == {}

    session = await agent.new_session(cwd=_cwd(tmp_path))
    with pytest.raises(RequestError) as resumed:
        await agent.resume_session(session_id=session.session_id, cwd=_cwd(tmp_path), system_prompt=prompt)
    assert resumed.value.code == -32602
    assert agent._sessions[session.session_id].active is True


@pytest.mark.asyncio
async def test_v2_prompt_returns_message_id_and_reports_idle(tmp_path: Path) -> None:
    class _Harness:
        async def stream(self, request: dict[str, Any]) -> Any:
            assert request["messages"][0]["content"] == "hello"
            yield {"type": "token", "content": "hi"}

    agent = build_harness_acp_v2_agent(_Harness(), agent_id="main")
    conn = _Conn()
    agent.on_connect(conn)
    created = await agent.new_session(cwd=_cwd(tmp_path))
    accepted = await agent.prompt(
        session_id=created.session_id,
        prompt=[{"type": "text", "text": "hello"}],
    )
    assert accepted.message_id
    await _wait_idle(agent, created.session_id)
    kinds = conn.kinds()
    assert "user_message" in kinds
    assert "state_update" in kinds
    assert "agent_message_chunk" in kinds
    user = next(update for _sid, update in conn.updates if update.session_update == "user_message")
    assert user.message_id == accepted.message_id
    chunk = next(update for _sid, update in conn.updates if update.session_update == "agent_message_chunk")
    assert chunk.message_id
    idle = [update for _sid, update in conn.updates if update.session_update == "state_update"][-1]
    assert idle.state == "idle"
    assert idle.stop_reason == "end_turn"


@pytest.mark.asyncio
async def test_v2_prompt_rejects_unsupported_content_and_unknown_session(tmp_path: Path) -> None:
    agent = build_harness_acp_v2_agent(object(), agent_id="main")
    created = await agent.new_session(cwd=_cwd(tmp_path))
    with pytest.raises(RequestError) as empty:
        await agent.prompt(session_id=created.session_id, prompt=[])
    assert empty.value.code == -32602
    with pytest.raises(RequestError) as image:
        await agent.prompt(
            session_id=created.session_id,
            prompt=[{"type": "image", "data": "abc", "mimeType": "image/png"}],
        )
    assert image.value.code == -32602
    with pytest.raises(RequestError) as missing:
        await agent.prompt(session_id="missing", prompt=[{"type": "text", "text": "hi"}])
    assert missing.value.code == -32002
    assert missing.value.data == {"sessionId": "missing"}


@pytest.mark.asyncio
async def test_v2_resource_link_is_accepted(tmp_path: Path) -> None:
    seen: list[str] = []

    class _Harness:
        async def stream(self, request: dict[str, Any]) -> Any:
            seen.append(str(request["messages"][0]["content"]))
            if False:  # pragma: no cover
                yield {}

    agent = build_harness_acp_v2_agent(_Harness(), agent_id="main")
    created = await agent.new_session(cwd=_cwd(tmp_path))
    await agent.prompt(
        session_id=created.session_id,
        prompt=[
            {"type": "text", "text": "read this"},
            {"type": "resource_link", "name": "notes.txt", "uri": "file:///tmp/notes.txt"},
        ],
    )
    await _wait_idle(agent, created.session_id)
    assert "file:///tmp/notes.txt" in seen[0]


@pytest.mark.asyncio
async def test_v2_resume_replay_and_current_state(tmp_path: Path) -> None:
    class _Msg:
        def __init__(self, type_: str, content: str) -> None:
            self.type = type_
            self.content = content

    class _Harness:
        async def aget_history(self, thread_id: str, *, limit: int | None = 50) -> list[Any]:
            assert limit is None
            return [_Msg("human", "hello"), _Msg("ai", "world"), _Msg("tool", "skip")]

    agent = build_harness_acp_v2_agent(_Harness(), agent_id="main")
    conn = _Conn()
    agent.on_connect(conn)
    created = await agent.new_session(cwd=_cwd(tmp_path))
    await agent.close_session(session_id=created.session_id)

    conn.updates.clear()
    await agent.resume_session(session_id=created.session_id, cwd=_cwd(tmp_path))
    assert "replay_complete" not in conn.kinds()
    assert conn.kinds()[-2:] == ["state_update", "session_info_update"]

    await agent.close_session(session_id=created.session_id)
    conn.updates.clear()
    await agent.resume_session(
        session_id=created.session_id,
        cwd=_cwd(tmp_path),
        replay_from={"type": "start"},
    )
    kinds = conn.kinds()
    assert kinds[0] == "user_message"
    assert "agent_message" in kinds
    assert "tool_call_update" in kinds
    assert kinds.index("replay_complete") < kinds.index("state_update")
    assert kinds[-2:] == ["state_update", "session_info_update"]

    with pytest.raises(RequestError) as bad:
        await agent.resume_session(
            session_id=created.session_id,
            cwd=_cwd(tmp_path),
            replay_from={"type": "cursor"},
        )
    assert bad.value.code == -32602

    with pytest.raises(RequestError) as missing:
        await agent.resume_session(session_id="nope", cwd=_cwd(tmp_path))
    assert missing.value.code == -32002


@pytest.mark.asyncio
async def test_v2_idempotent_prompt_reuses_message_id(tmp_path: Path) -> None:
    calls = {"n": 0}

    class _Harness:
        async def stream(self, request: dict[str, Any]) -> Any:
            calls["n"] += 1
            if False:  # pragma: no cover
                yield {}

    agent = build_harness_acp_v2_agent(_Harness(), agent_id="main")
    created = await agent.new_session(cwd=_cwd(tmp_path))
    prompt = [{"type": "text", "text": "once"}]
    first = await agent.prompt(session_id=created.session_id, prompt=prompt, idempotency_key="key-1")
    await _wait_idle(agent, created.session_id)
    second = await agent.prompt(session_id=created.session_id, prompt=prompt, idempotency_key="key-1")
    assert second.message_id == first.message_id
    assert calls["n"] == 1
    with pytest.raises(RequestError) as reused:
        await agent.prompt(
            session_id=created.session_id,
            prompt=[{"type": "text", "text": "other"}],
            idempotency_key="key-1",
        )
    assert reused.value.code == -32602


@pytest.mark.asyncio
async def test_v2_cancel_and_close_report_cancelled(tmp_path: Path) -> None:
    started = asyncio.Event()

    class _Harness:
        async def stream(self, request: dict[str, Any]) -> Any:
            started.set()
            for _ in range(40):
                await asyncio.sleep(0.05)
                yield {"type": "token", "content": "."}

    agent = build_harness_acp_v2_agent(_Harness(), agent_id="main")
    conn = _Conn()
    agent.on_connect(conn)
    created = await agent.new_session(cwd=_cwd(tmp_path))
    await agent.prompt(session_id=created.session_id, prompt=[{"type": "text", "text": "hi"}])
    await started.wait()
    await agent.cancel_session(session_id=created.session_id)
    await _wait_idle(agent, created.session_id)
    idle = [update for _sid, update in conn.updates if update.session_update == "state_update"][-1]
    assert idle.stop_reason == "cancelled"

    started.clear()
    conn.updates.clear()
    await agent.prompt(session_id=created.session_id, prompt=[{"type": "text", "text": "again"}])
    await started.wait()
    closed = await agent.close_session(session_id=created.session_id)
    assert closed is not None
    idle = [update for _sid, update in conn.updates if update.session_update == "state_update"][-1]
    assert idle.state == "idle"
    assert idle.stop_reason == "cancelled"
    again = await agent.close_session(session_id=created.session_id)
    assert again is not None
    listed = await agent.list_sessions()
    assert any(item.session_id == created.session_id for item in listed.sessions)


@pytest.mark.asyncio
async def test_v2_multi_expert_config_option_uses_config_id(tmp_path: Path) -> None:
    experts = [
        ACPExpertOption(value="main", name="Main"),
        ACPExpertOption(value="ops", name="Ops"),
    ]
    seen: list[str] = []

    class _Harness:
        async def stream(self, request: dict[str, Any]) -> Any:
            seen.append(str(request.get("agent_id")))
            seen.append(str(request.get("thread_id")))
            if False:  # pragma: no cover
                yield {}

    live = {"main": _Harness(), "ops": _Harness()}
    agent = build_harness_acp_v2_agent(
        live["main"],
        agent_id="main",
        experts=experts,
        resolve_harness=live.__getitem__,
    )
    created = await agent.new_session(cwd=_cwd(tmp_path))
    assert created.config_options is not None
    option = created.config_options[0]
    assert option.config_id == ACP_EXPERT_CONFIG_ID
    assert option.category == ACP_EXPERT_CATEGORY
    assert option.current_value == "main"

    switched = await agent.set_config_option(
        config_id=ACP_EXPERT_CONFIG_ID,
        session_id=created.session_id,
        value="ops",
        type="id",
    )
    assert switched.config_options[0].current_value == "ops"
    await agent.prompt(session_id=created.session_id, prompt=[{"type": "text", "text": "hi"}])
    await _wait_idle(agent, created.session_id)
    assert seen[0] == "ops"
    assert seen[1] == f"acp:{created.session_id}:ops"


@pytest.mark.asyncio
async def test_v2_expert_switch_during_turn_applies_to_next_prompt(tmp_path: Path) -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    seen: list[str] = []

    class _Harness:
        def __init__(self, name: str) -> None:
            self.name = name

        async def stream(self, request: dict[str, Any]) -> Any:
            seen.append(self.name)
            if self.name == "main":
                started.set()
                await release.wait()
            if False:  # pragma: no cover
                yield {}

    live = {"main": _Harness("main"), "ops": _Harness("ops")}
    experts = [ACPExpertOption(value="main", name="Main"), ACPExpertOption(value="ops", name="Ops")]
    agent = build_harness_acp_v2_agent(
        live["main"],
        agent_id="main",
        experts=experts,
        resolve_harness=live.__getitem__,
    )
    created = await agent.new_session(cwd=_cwd(tmp_path))
    await agent.prompt(session_id=created.session_id, prompt=[{"type": "text", "text": "first"}])
    await started.wait()
    switched = await agent.set_config_option(
        config_id=ACP_EXPERT_CONFIG_ID,
        session_id=created.session_id,
        value="ops",
        type="id",
    )
    assert switched.config_options[0].current_value == "ops"
    release.set()
    await _wait_idle(agent, created.session_id)
    await agent.prompt(session_id=created.session_id, prompt=[{"type": "text", "text": "second"}])
    await _wait_idle(agent, created.session_id)
    assert seen == ["main", "ops"]


@pytest.mark.asyncio
async def test_v2_wire_initialize_selects_requested_version(tmp_path: Path) -> None:
    agent_sock, client_sock = socket.socketpair()
    agent_sock.setblocking(False)
    client_sock.setblocking(False)
    agent_reader, agent_writer = await asyncio.open_connection(sock=agent_sock)
    client_reader, client_writer = await asyncio.open_connection(sock=client_sock)

    router = AgentProtocolRouter(
        v1=lambda _conn: build_harness_acp_agent(object(), agent_id="main"),
        v2=lambda _conn: build_harness_acp_v2_agent(object(), agent_id="main"),
    )
    connection = router.connect(agent_writer, agent_reader)
    listen = asyncio.create_task(connection.listen())
    try:
        request = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": 2,
                "info": {"name": "client", "version": "1.0.0"},
                "capabilities": {},
            },
        }
        client_writer.write(json.dumps(request).encode() + b"\n")
        await client_writer.drain()
        line = await asyncio.wait_for(client_reader.readline(), timeout=2)
        payload = json.loads(line)
        assert payload["result"]["protocolVersion"] == 2
        assert payload["result"]["info"]["name"] == "octop"
        assert "session" in payload["result"]["capabilities"]

        client_writer.write(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/new",
                    "params": {"cwd": str(tmp_path)},
                },
            ).encode()
            + b"\n",
        )
        await client_writer.drain()
        created = json.loads(await asyncio.wait_for(client_reader.readline(), timeout=2))
        assert created["result"]["sessionId"]
    finally:
        listen.cancel()
        client_writer.close()
        agent_writer.close()
        await asyncio.gather(listen, return_exceptions=True)


@pytest.mark.asyncio
async def test_wire_rejects_protocol_version_below_supported() -> None:
    agent_sock, client_sock = socket.socketpair()
    agent_sock.setblocking(False)
    client_sock.setblocking(False)
    agent_reader, agent_writer = await asyncio.open_connection(sock=agent_sock)
    client_reader, client_writer = await asyncio.open_connection(sock=client_sock)
    router = AgentProtocolRouter(
        v1=lambda _conn: build_harness_acp_agent(object(), agent_id="main"),
        v2=lambda _conn: build_harness_acp_v2_agent(object(), agent_id="main"),
    )
    connection = router.connect(agent_writer, agent_reader)
    listen = asyncio.create_task(connection.listen())
    try:
        client_writer.write(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": 0, "info": {"name": "client", "version": "1"}, "capabilities": {}},
                },
            ).encode()
            + b"\n",
        )
        await client_writer.drain()
        payload = json.loads(await asyncio.wait_for(client_reader.readline(), timeout=2))
        assert payload["error"]["code"] == -32022
        assert payload["error"]["data"] == {"requested": 0, "supported": [1, 2]}
    finally:
        listen.cancel()
        client_writer.close()
        agent_writer.close()
        await asyncio.gather(listen, return_exceptions=True)


@pytest.mark.asyncio
async def test_invalid_request_id_returns_invalid_request() -> None:
    from octop_harness.acp.request_ids import RejectInvalidRequestIds

    class _Inner:
        def __init__(self) -> None:
            self.inbox = [
                {"jsonrpc": "2.0", "id": None, "method": "initialize", "params": {}},
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            ]
            self.sent: list[dict[str, Any]] = []

        async def receive(self) -> dict[str, Any] | None:
            return self.inbox.pop(0) if self.inbox else None

        async def send(self, message: dict[str, Any]) -> None:
            self.sent.append(message)

    inner = _Inner()
    transport = RejectInvalidRequestIds(inner)
    accepted = await transport.receive()
    assert accepted is not None and accepted["id"] == 1
    assert inner.sent == [
        {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid request"}},
    ]


@pytest.mark.asyncio
async def test_v2_replay_and_idempotency_keep_every_retained_prompt(tmp_path: Path) -> None:
    class _Msg:
        def __init__(self, index: int) -> None:
            self.type = "human"
            self.content = f"prompt {index}"
            self.id = f"msg_{index}"

    class _Harness:
        async def aget_history(self, thread_id: str, *, limit: int | None = 50) -> list[Any]:
            assert limit is None
            return [_Msg(index) for index in range(501)]

    agent = build_harness_acp_v2_agent(
        _Harness(),
        agent_id="main",
        session_store=ACPSessionStore(tmp_path / "sessions"),
    )
    conn = _Conn()
    agent.on_connect(conn)
    created = await agent.new_session(cwd=_cwd(tmp_path))
    session = agent._sessions[created.session_id]
    for index in range(201):
        session.idempotency[f"key-{index}"] = _IdempotentPrompt(message_id=f"msg_{index}", fingerprint="fp")
    await agent._persist(created.session_id, session)
    saved = agent._store.load(created.session_id)
    assert saved is not None
    assert len(saved["keys"]) == 201

    await agent.close_session(session_id=created.session_id)
    conn.updates.clear()
    await agent.resume_session(
        session_id=created.session_id,
        cwd=_cwd(tmp_path),
        replay_from={"type": "start"},
    )
    user_messages = [update for _sid, update in conn.updates if update.session_update == "user_message"]
    assert len(user_messages) == 501
    assert user_messages[0].message_id == "msg_0"


@pytest.mark.asyncio
async def test_repeated_initialize_after_a_completed_handshake_is_invalid_request() -> None:
    from octop_harness.acp.request_ids import RejectRepeatedInitialize

    class _Inner:
        def __init__(self, inbox: list[dict[str, Any]]) -> None:
            self.inbox = inbox
            self.sent: list[dict[str, Any]] = []

        async def receive(self) -> dict[str, Any] | None:
            return self.inbox.pop(0) if self.inbox else None

        async def send(self, message: dict[str, Any]) -> None:
            self.sent.append(message)

    def _init(request_id: int, version: int) -> dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": "initialize",
            "params": {"protocolVersion": version, "info": {"name": "c", "version": "1"}, "capabilities": {}},
        }

    inner = _Inner([_init(1, 2), _init(2, 2), _init(3, 1), {"jsonrpc": "2.0", "id": 4, "method": "session/list"}])
    transport = RejectRepeatedInitialize(inner)
    # First initialize passes through and its successful reply completes the handshake.
    first = await transport.receive()
    assert first is not None and first["id"] == 1
    await transport.send({"jsonrpc": "2.0", "id": 1, "result": {"protocolVersion": 2}})
    # Any later initialize is -32600, whatever version it asks for: receive() answers
    # it inline and moves on, so both are refused before the next real request surfaces.
    third = await asyncio.wait_for(transport.receive(), timeout=2)
    refused = [message for message in inner.sent if "error" in message]
    assert [message["id"] for message in refused] == [2, 3]
    assert all(message["error"]["code"] == -32600 for message in refused)
    # Other requests are untouched.
    # receive() already skipped both refused initializes and surfaced the next request.
    assert third is not None and third["method"] == "session/list"

    # A failed first handshake does not count, so a retry with a supported version is allowed.
    retry_inner = _Inner([_init(1, 99), _init(2, 2)])
    retry_transport = RejectRepeatedInitialize(retry_inner)
    assert (await retry_transport.receive()) is not None
    await retry_transport.send({"jsonrpc": "2.0", "id": 1, "error": {"code": -32022, "message": "unsupported"}})
    retried = await retry_transport.receive()
    assert retried is not None and retried["id"] == 2
    assert not [message for message in retry_inner.sent if message.get("error", {}).get("code") == -32600]
