"""Inbound ACP turn behavior shared by the v1 and v2 servers."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from acp.exceptions import RequestError

from octop_harness.acp.server import ACPExpertOption, build_harness_acp_agent
from octop_harness.acp.server_v2 import ACP_V2_AGENT_META_KEY, build_harness_acp_v2_agent
from octop_harness.acp.session_store import ACPSessionStore

_APPROVAL = {
    "type": "hitl_required",
    "request": {
        "action_requests": [{"name": "execute", "args": {"command": "make"}}],
        "review_configs": [{"action_name": "execute", "allowed_decisions": ["approve", "reject"]}],
    },
}


def _tool(call_id: str, text: str, status: str = "success") -> Any:
    return SimpleNamespace(type="tool", content=text, tool_call_id=call_id, name="t", status=status)


class _Conn:
    """Records updates and answers permission requests from a scripted list."""

    def __init__(self, answers: list[str] | None = None) -> None:
        self.updates: list[Any] = []
        self.answers = list(answers or [])
        self.asked: list[dict[str, Any]] = []
        self.ask_cancelled = False

    async def session_update(self, session_id: str, update: Any, **_kwargs: Any) -> None:
        self.updates.append(update)

    async def request_permission(self, **kwargs: Any) -> Any:
        self.asked.append(kwargs)
        answer = self.answers.pop(0) if self.answers else "allow"
        if answer == "hang":
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self.ask_cancelled = True
                raise
        if answer == "cancelled":
            return SimpleNamespace(outcome=SimpleNamespace(outcome="cancelled"))
        return SimpleNamespace(outcome=SimpleNamespace(outcome="selected", option_id=answer))

    def dumps(self) -> list[dict[str, Any]]:
        return [update.model_dump(mode="json", by_alias=True, exclude_unset=True) for update in self.updates]

    def kinds(self) -> list[str]:
        return [item["sessionUpdate"] for item in self.dumps()]


class _Scripted:
    """Harness that replays chunk lists: one for the first stream, then one per resume."""

    def __init__(self, first: list[Any], resumes: list[list[Any]] | None = None) -> None:
        self.first = first
        self.resumes = list(resumes or [])
        self.requests: list[dict[str, Any]] = []
        self.decisions: list[list[dict[str, Any]]] = []
        self.cancelled = asyncio.Event()

    async def _play(self, chunks: list[Any]) -> Any:
        for chunk in chunks:
            if isinstance(chunk, BaseException):
                raise chunk
            if chunk == "wait":
                await self.cancelled.wait()
                continue
            await asyncio.sleep(0)
            yield chunk

    def stream(self, request: dict[str, Any]) -> Any:
        self.requests.append(request)
        return self._play(self.first)

    def resume_hitl(self, thread_id: str, decisions: list[dict[str, Any]]) -> Any:
        self.decisions.append(decisions)
        return self._play(self.resumes.pop(0) if self.resumes else [])

    def cancel(self, thread_id: str) -> None:
        self.cancelled.set()


async def _idle(agent: Any, session_id: str) -> None:
    session = agent._sessions[session_id]
    for _ in range(200):
        task = session.turn_task
        if task is not None and not task.done():
            await asyncio.wait({task})
        if session.state == "idle" and not session.held:
            return
        await asyncio.sleep(0.005)
    raise AssertionError("session did not become idle")


async def _v2(harness: Any, tmp_path: Path, conn: _Conn | None = None, **kwargs: Any) -> tuple[Any, _Conn, str]:
    agent = build_harness_acp_v2_agent(harness, agent_id="main", **kwargs)
    conn = conn or _Conn()
    agent.on_connect(conn)
    created = await agent.new_session(cwd=str(tmp_path))
    return agent, conn, created.session_id


def _text(text: str) -> list[dict[str, str]]:
    return [{"type": "text", "text": text}]


@pytest.mark.asyncio
async def test_v2_text_is_appended_and_split_around_tool_calls(tmp_path: Path) -> None:
    harness = _Scripted(
        [
            {"type": "token", "content": "ha"},
            {"type": "token", "content": "ha"},
            {"type": "tool_call_chunk", "id": "call_1", "name": "read_file", "args": '{"path":"a"}', "index": 0},
            {"type": "tool_result", "messages": [_tool("call_1", "body")]},
            {"type": "token", "content": "done"},
        ],
    )
    agent, conn, sid = await _v2(harness, tmp_path)
    await agent.prompt(session_id=sid, prompt=_text("go"))
    await _idle(agent, sid)

    chunks = [item for item in conn.dumps() if item["sessionUpdate"] == "agent_message_chunk"]
    assert [item["content"]["text"] for item in chunks] == ["ha", "ha", "done"]
    # Text after the tool call is a new message, so it is shown below the tool call.
    assert chunks[0]["messageId"] == chunks[1]["messageId"] != chunks[2]["messageId"]

    tools = [item for item in conn.dumps() if item["sessionUpdate"] == "tool_call_update"]
    assert tools[0] == {
        "sessionUpdate": "tool_call_update",
        "toolCallId": "call_1",
        "name": "read_file",
        "title": "read_file",
        "kind": "read",
        "status": "in_progress",
        "rawInput": {"path": "a"},
    }
    # The completion only carries what changed; a null would reset the client's copy.
    assert set(tools[1]) == {"sessionUpdate", "toolCallId", "status", "content"}
    assert tools[1]["status"] == "completed"


@pytest.mark.asyncio
async def test_v2_failed_turn_reports_error_and_closes_tool_calls(tmp_path: Path) -> None:
    harness = _Scripted(
        [
            {"type": "tool_call_chunk", "id": "call_e", "name": "execute", "args": "{}", "index": 0},
            RuntimeError("Incorrect API key provided: sk-live-SECRET123"),
        ],
    )
    agent, conn, sid = await _v2(harness, tmp_path)
    await agent.prompt(session_id=sid, prompt=_text("go"))
    await _idle(agent, sid)

    idle = conn.dumps()[-1]
    assert idle["state"] == "idle"
    assert idle["stopReason"] == "error"
    assert idle["error"]["code"] == -32603
    assert "SECRET123" not in idle["error"]["message"]
    statuses = [item.get("status") for item in conn.dumps() if item["sessionUpdate"] == "tool_call_update"]
    assert statuses[-1] == "failed"
    assert "agent_message" not in conn.kinds()


@pytest.mark.asyncio
async def test_v2_prompt_is_not_inserted_when_the_expert_cannot_start(tmp_path: Path) -> None:
    harness = _Scripted([{"type": "token", "content": "hi"}])
    broken = False

    def resolve(expert_id: str) -> Any:
        if broken:
            raise RuntimeError("agent failed to start")
        return harness

    agent, conn, sid = await _v2(
        None,
        tmp_path,
        experts=[ACPExpertOption(value="main", name="Main")],
        resolve_harness=resolve,
    )
    # Creating the session needs the expert running, so it stops only afterwards.
    broken = True
    with pytest.raises(RequestError) as excinfo:
        await agent.prompt(session_id=sid, prompt=_text("hello"), idempotency_key="key-1")
    assert excinfo.value.code == -32603
    assert conn.updates == []
    assert "key-1" not in agent._sessions[sid].idempotency

    broken = False
    await agent.prompt(session_id=sid, prompt=_text("hello"), idempotency_key="key-1")
    await _idle(agent, sid)
    assert len(harness.requests) == 1


@pytest.mark.asyncio
async def test_v2_prompt_sent_while_closing_is_cancelled_and_never_runs(tmp_path: Path) -> None:
    harness = _Scripted([{"type": "token", "content": "a"}, "wait"])
    agent, _conn, sid = await _v2(harness, tmp_path)
    await agent.prompt(session_id=sid, prompt=_text("first"))
    await asyncio.sleep(0.02)

    closing = asyncio.create_task(agent.close_session(session_id=sid))
    await asyncio.sleep(0)
    late = asyncio.create_task(agent.prompt(session_id=sid, prompt=_text("second")))
    await closing
    with pytest.raises(RequestError) as excinfo:
        await late
    assert excinfo.value.code == -32800
    await asyncio.sleep(0.02)
    assert len(harness.requests) == 1


@pytest.mark.asyncio
async def test_v2_session_setup_and_list_validate_their_parameters(tmp_path: Path) -> None:
    agent = build_harness_acp_v2_agent(object(), agent_id="main")
    absolute = str(tmp_path / "server")
    cases: list[Any] = [
        [{"type": "stdio", "name": "a", "command": "server"}],
        [{"type": "stdio", "name": "a", "command": absolute}, {"type": "stdio", "name": "a", "command": absolute}],
        [{"type": "http", "name": "h", "url": "https://example.com/mcp"}],
        [{"type": "sse", "name": "s", "url": "https://example.com/sse"}],
    ]
    for servers in cases:
        with pytest.raises(RequestError) as excinfo:
            await agent.new_session(cwd=str(tmp_path), mcp_servers=servers)
        assert excinfo.value.code == -32602
    assert agent._sessions == {}

    for bad in ({"cwd": "relative/dir"}, {"cursor": ""}, {"cursor": "abc"}):
        with pytest.raises(RequestError) as excinfo:
            await agent.list_sessions(**bad)
        assert excinfo.value.code == -32602
    listed = await agent.list_sessions(cwd=str(tmp_path / "gone"))
    assert listed.sessions == []


@pytest.mark.asyncio
async def test_v2_list_is_newest_first_and_carries_title(tmp_path: Path) -> None:
    harness = _Scripted([{"type": "token", "content": "hi"}])
    agent, _conn, first = await _v2(harness, tmp_path)
    second = (await agent.new_session(cwd=str(tmp_path))).session_id
    await agent.prompt(session_id=first, prompt=_text("Fix the login page\nmore detail"))
    await _idle(agent, first)

    listed = (await agent.list_sessions()).sessions
    assert [item.session_id for item in listed] == [first, second]
    assert listed[0].title == "Fix the login page"
    assert listed[0].updated_at is not None
    assert listed[0].field_meta == {ACP_V2_AGENT_META_KEY: "main"}


@pytest.mark.asyncio
@pytest.mark.parametrize(("answer", "decision"), [("allow", "approve"), ("reject", "reject"), ("cancelled", "reject")])
async def test_v2_approval_is_asked_and_the_turn_resumes(tmp_path: Path, answer: str, decision: str) -> None:
    harness = _Scripted(
        [{"type": "tool_call_chunk", "id": "call_x", "name": "execute", "args": "{}", "index": 0}, _APPROVAL],
        resumes=[[{"type": "tool_result", "messages": [_tool("call_x", "built")]}, {"type": "token", "content": "ok"}]],
    )
    conn = _Conn([answer])
    agent, conn, sid = await _v2(harness, tmp_path, conn)
    await agent.prompt(session_id=sid, prompt=_text("build"))
    await _idle(agent, sid)

    assert harness.decisions[0][0]["type"] == decision
    asked = conn.asked[0]
    assert asked["subject"].tool_call.tool_call_id == "call_x"
    assert [option.kind for option in asked["options"]] == ["allow_once", "reject_once"]
    states = [item["state"] for item in conn.dumps() if item["sessionUpdate"] == "state_update"]
    assert states == ["running", "requires_action", "running", "idle"]
    statuses = [item["status"] for item in conn.dumps() if item.get("status") and "toolCallId" in item]
    # A rejected call is cancelled and stays cancelled even when its result arrives later.
    assert statuses[-1] == ("completed" if decision == "approve" else "cancelled")


@pytest.mark.asyncio
async def test_v2_cancel_while_waiting_for_approval_withdraws_the_request(tmp_path: Path) -> None:
    harness = _Scripted(
        [{"type": "tool_call_chunk", "id": "call_x", "name": "execute", "args": "{}", "index": 0}, _APPROVAL],
    )
    conn = _Conn(["hang"])
    agent, conn, sid = await _v2(harness, tmp_path, conn)
    await agent.prompt(session_id=sid, prompt=_text("build"))
    for _ in range(100):
        if conn.asked:
            break
        await asyncio.sleep(0.005)
    await agent.cancel_session(session_id=sid)
    await _idle(agent, sid)

    assert conn.ask_cancelled
    assert harness.decisions == []
    last = conn.dumps()[-1]
    assert (last["state"], last["stopReason"]) == ("idle", "cancelled")
    statuses = [item.get("status") for item in conn.dumps() if item["sessionUpdate"] == "tool_call_update"]
    assert statuses[-1] == "cancelled"


@pytest.mark.asyncio
async def test_v2_question_to_the_user_is_declined_without_a_permission_prompt(tmp_path: Path) -> None:
    question = {"type": "hitl_required", "request": {"action_requests": [{"name": "ask_user_question"}]}}
    harness = _Scripted([question], resumes=[[{"type": "token", "content": "Which file?"}]])
    agent, conn, sid = await _v2(harness, tmp_path)
    await agent.prompt(session_id=sid, prompt=_text("go"))
    await _idle(agent, sid)

    assert conn.asked == []
    assert harness.decisions[0][0]["type"] == "reject"
    assert "requires_action" not in [item.get("state") for item in conn.dumps()]


class _Recording:
    """Harness that keeps its history, like a checkpoint that outlives the process."""

    def __init__(self) -> None:
        self.history: list[Any] = []
        self.calls = 0

    async def stream(self, request: dict[str, Any]) -> Any:
        self.calls += 1
        message = request["messages"][0]
        self.history.append(SimpleNamespace(type="human", content=message["content"], id=message["id"]))
        yield {"type": "token", "content": "hi"}
        self.history.append(SimpleNamespace(type="ai", content="hi", id="ai-1", tool_calls=[]))

    async def aget_history(self, thread_id: str, *, limit: int | None = 50) -> list[Any]:
        _ = limit
        return list(self.history)


@pytest.mark.asyncio
async def test_v2_session_survives_a_restart(tmp_path: Path) -> None:
    store = ACPSessionStore(tmp_path / "sessions")
    harness = _Recording()
    experts = [ACPExpertOption(value="main", name="Main"), ACPExpertOption(value="ops", name="Ops")]

    first, _conn, sid = await _v2(harness, tmp_path, experts=experts, session_store=store)
    await first.set_config_option(config_id="expert", session_id=sid, value="ops", type="id")
    inserted = await first.prompt(session_id=sid, prompt=_text("hello"), idempotency_key="key-1")
    await _idle(first, sid)

    # A new process: nothing in memory, only the store and the harness history.
    second = build_harness_acp_v2_agent(harness, agent_id="main", experts=experts, session_store=store)
    conn = _Conn()
    second.on_connect(conn)
    listed = (await second.list_sessions()).sessions
    assert [(item.session_id, item.title) for item in listed] == [(sid, "hello")]

    resumed = await second.resume_session(session_id=sid, cwd=str(tmp_path), replay_from={"type": "start"})
    assert resumed.config_options[0].current_value == "ops"
    replayed = conn.dumps()
    assert replayed[0]["sessionUpdate"] == "user_message"
    assert replayed[0]["messageId"] == inserted.message_id
    assert [item["sessionUpdate"] for item in replayed] == [
        "user_message",
        "agent_message",
        "replay_complete",
        "state_update",
        "session_info_update",
    ]
    assert replayed[-1]["title"] == "hello"

    retried = await second.prompt(session_id=sid, prompt=_text("hello"), idempotency_key="key-1")
    assert retried.message_id == inserted.message_id
    assert harness.calls == 1


@pytest.mark.asyncio
async def test_v2_replay_during_a_running_turn_includes_the_text_so_far(tmp_path: Path) -> None:
    harness = _Scripted([{"type": "token", "content": "Hello "}, "wait", {"type": "token", "content": "world"}])
    agent, conn, sid = await _v2(harness, tmp_path)
    await agent.prompt(session_id=sid, prompt=_text("go"))
    await asyncio.sleep(0.02)

    conn.updates.clear()
    await agent.resume_session(session_id=sid, cwd=str(tmp_path), replay_from={"type": "start"})
    replayed = conn.dumps()
    assert [item["sessionUpdate"] for item in replayed] == [
        "user_message",
        "agent_message",
        "replay_complete",
        "state_update",
        "session_info_update",
    ]
    assert replayed[1]["content"][0]["text"] == "Hello "

    conn.updates.clear()
    harness.cancelled.set()
    await _idle(agent, sid)
    live = conn.dumps()
    # The next chunk appends to the replayed message.
    assert live[0]["messageId"] == replayed[1]["messageId"]
    assert live[0]["content"]["text"] == "world"


@pytest.mark.asyncio
async def test_v2_expert_switch_notifies_the_client(tmp_path: Path) -> None:
    experts = [ACPExpertOption(value="main", name="Main"), ACPExpertOption(value="ops", name="Ops")]
    agent, conn, sid = await _v2(
        None,
        tmp_path,
        experts=experts,
        resolve_harness={"main": object(), "ops": object()}.__getitem__,
    )
    await agent.set_config_option(config_id="expert", session_id=sid, value="ops", type="id")
    update = conn.dumps()[-1]
    assert update["sessionUpdate"] == "config_option_update"
    assert update["configOptions"][0]["currentValue"] == "ops"


async def _v1(harness: Any, tmp_path: Path, conn: _Conn, **kwargs: Any) -> tuple[Any, str]:
    agent = build_harness_acp_agent(harness, agent_id="main", **kwargs)
    agent.on_connect(conn)
    created = await agent.new_session(cwd=str(tmp_path))
    return agent, created.session_id


@pytest.mark.asyncio
async def test_v1_failed_turn_is_an_error_response(tmp_path: Path) -> None:
    harness = _Scripted(
        [
            {"type": "tool_call_chunk", "id": "call_e", "name": "execute", "args": "{}", "index": 0},
            RuntimeError("provider down, token=abcdef123456"),
        ],
    )
    conn = _Conn()
    agent, sid = await _v1(harness, tmp_path, conn)
    with pytest.raises(RequestError) as excinfo:
        await agent.prompt(prompt=_text("go"), session_id=sid)
    assert excinfo.value.code == -32603
    assert "abcdef123456" not in str(excinfo.value.data)
    assert conn.updates[-1].status == "failed"


@pytest.mark.asyncio
async def test_v1_approval_reject_resumes_with_a_reject_decision(tmp_path: Path) -> None:
    harness = _Scripted(
        [{"type": "tool_call_chunk", "id": "call_x", "name": "execute", "args": "{}", "index": 0}, _APPROVAL],
        resumes=[[{"type": "token", "content": "skipped"}]],
    )
    conn = _Conn(["reject"])
    agent, sid = await _v1(harness, tmp_path, conn)
    result = await agent.prompt(prompt=_text("build"), session_id=sid)

    assert result.stop_reason == "end_turn"
    assert harness.decisions[0][0]["type"] == "reject"
    assert conn.asked[0]["tool_call"].tool_call_id == "call_x"
    texts = [update.content.text for update in conn.updates if update.session_update == "agent_message_chunk"]
    assert texts == ["skipped"]
    statuses = [update.status for update in conn.updates if getattr(update, "tool_call_id", "") == "call_x"]
    assert statuses[-1] == "failed"


@pytest.mark.asyncio
async def test_v1_load_restores_the_expert_chosen_before_a_restart(tmp_path: Path) -> None:
    store = ACPSessionStore(tmp_path / "sessions")
    experts = [ACPExpertOption(value="main", name="Main"), ACPExpertOption(value="ops", name="Ops")]
    resolve = {"main": object(), "ops": object()}.__getitem__

    first = build_harness_acp_agent(
        None, agent_id="main", experts=experts, resolve_harness=resolve, session_store=store
    )
    created = await first.new_session(cwd=str(tmp_path))
    await first.set_config_option(config_id="expert", session_id=created.session_id, value="ops")

    second = build_harness_acp_agent(
        None, agent_id="main", experts=experts, resolve_harness=resolve, session_store=store
    )
    loaded = await second.load_session(cwd=str(tmp_path), session_id=created.session_id)
    assert loaded.config_options[0].current_value == "ops"


class _Rooted(_Scripted):
    """Expert that can only work under ``root``, like one whose storage is a jail."""

    def __init__(self, root: Path) -> None:
        super().__init__([{"type": "token", "content": "hi"}])
        self.root = root

    def working_dir_problem(self, path: str) -> str | None:
        return None if Path(path).is_relative_to(self.root) else "the directory is outside the agent's storage root"


def _refused(excinfo: pytest.ExceptionInfo[RequestError], cwd: Path) -> None:
    assert excinfo.value.code == -32602
    assert excinfo.value.data == {"cwd": str(cwd), "reason": "the directory is outside the agent's storage root"}


def _two_rooted_experts(tmp_path: Path) -> tuple[dict[str, Any], Path, Path]:
    """``main`` can work anywhere under ``tmp_path``; ``ops`` only in its own directory."""
    project = tmp_path / "project"
    experts = {
        "experts": [ACPExpertOption(value="main", name="Main"), ACPExpertOption(value="ops", name="Ops")],
        "resolve_harness": {"main": _Rooted(tmp_path), "ops": _Rooted(tmp_path / "ops-home")}.__getitem__,
        "session_store": ACPSessionStore(tmp_path / "sessions"),
    }
    project.mkdir()
    (tmp_path / "ops-home").mkdir()
    return experts, project, tmp_path / "ops-home"


@pytest.mark.asyncio
async def test_v2_turn_runs_in_the_session_cwd(tmp_path: Path) -> None:
    harness = _Scripted(
        [{"type": "tool_call_chunk", "id": "call_x", "name": "execute", "args": "{}", "index": 0}, _APPROVAL],
        resumes=[[{"type": "token", "content": "ok"}]],
    )
    agent, _conn, sid = await _v2(harness, tmp_path)
    await agent.prompt(session_id=sid, prompt=_text("build"))
    await _idle(agent, sid)
    assert harness.requests[0]["working_dir"] == str(tmp_path)
    # The approval resumes the paused request; the harness keeps that request's directory.
    assert len(harness.decisions) == 1

    other = tmp_path / "other"
    other.mkdir()
    await agent.resume_session(session_id=sid, cwd=str(other))
    await agent.prompt(session_id=sid, prompt=_text("again"))
    await _idle(agent, sid)
    assert harness.requests[1]["working_dir"] == str(other)


@pytest.mark.asyncio
async def test_v1_turn_runs_in_the_session_cwd(tmp_path: Path) -> None:
    harness = _Scripted([{"type": "token", "content": "hi"}])
    agent, sid = await _v1(harness, tmp_path, _Conn())
    await agent.prompt(prompt=_text("go"), session_id=sid)
    assert harness.requests[0]["working_dir"] == str(tmp_path)


@pytest.mark.asyncio
async def test_v2_session_is_refused_when_the_expert_cannot_work_in_cwd(tmp_path: Path) -> None:
    store = ACPSessionStore(tmp_path / "sessions")
    agent = build_harness_acp_v2_agent(_Rooted(tmp_path / "home"), agent_id="main", session_store=store)
    outside = tmp_path / "project"
    outside.mkdir()

    with pytest.raises(RequestError) as excinfo:
        await agent.new_session(cwd=str(outside))
    _refused(excinfo, outside)
    assert agent._sessions == {}
    assert store.records() == []

    # Parameter checks still come first.
    with pytest.raises(RequestError) as excinfo:
        await agent.new_session(cwd="relative/dir")
    assert excinfo.value.data["reason"] == "cwd must be an absolute path"

    inside = tmp_path / "home" / "app"
    inside.mkdir(parents=True)
    created = await agent.new_session(cwd=str(inside))
    with pytest.raises(RequestError) as excinfo:
        await agent.resume_session(session_id=created.session_id, cwd=str(outside))
    _refused(excinfo, outside)
    assert agent._sessions[created.session_id].cwd == str(inside)
    assert [record["cwd"] for record in store.records()] == [str(inside)]


@pytest.mark.asyncio
async def test_v2_failed_resume_restores_the_previous_cwd(tmp_path: Path) -> None:
    class _Harness:
        async def aget_history(self, thread_id: str, *, limit: int | None = 50) -> list[Any]:
            raise RuntimeError("history unavailable")

    other = tmp_path / "other"
    other.mkdir()
    agent, _conn, sid = await _v2(_Harness(), tmp_path)
    await agent.close_session(session_id=sid)
    with pytest.raises(RequestError, match="Internal error"):
        await agent.resume_session(session_id=sid, cwd=str(other), replay_from={"type": "start"})
    assert agent._sessions[sid].cwd == str(tmp_path)
    assert agent._sessions[sid].active is False


@pytest.mark.asyncio
async def test_v2_switch_to_an_expert_that_cannot_work_in_cwd_is_refused(tmp_path: Path) -> None:
    experts, project, ops_home = _two_rooted_experts(tmp_path)
    agent, conn, sid = await _v2(None, project, **experts)

    with pytest.raises(RequestError) as excinfo:
        await agent.set_config_option(config_id="expert", session_id=sid, value="ops", type="id")
    _refused(excinfo, project)
    assert agent._sessions[sid].expert_id == "main"
    assert conn.updates == []
    assert experts["session_store"].load(sid)["expertId"] == "main"

    # The same expert is fine for a session that works inside its storage.
    allowed = (await agent.new_session(cwd=str(ops_home))).session_id
    await agent.set_config_option(config_id="expert", session_id=allowed, value="ops", type="id")
    assert agent._sessions[allowed].expert_id == "ops"


@pytest.mark.asyncio
async def test_v1_session_is_refused_when_the_expert_cannot_work_in_cwd(tmp_path: Path) -> None:
    store = ACPSessionStore(tmp_path / "sessions")
    agent = build_harness_acp_agent(_Rooted(tmp_path / "home"), agent_id="main", session_store=store)
    outside = tmp_path / "project"
    outside.mkdir()

    with pytest.raises(RequestError) as excinfo:
        await agent.new_session(cwd=str(outside))
    _refused(excinfo, outside)
    for call in (agent.load_session, agent.resume_session):
        with pytest.raises(RequestError) as excinfo:
            await call(cwd=str(outside), session_id="sess-1")
        _refused(excinfo, outside)
    assert agent._sessions == {}
    assert agent._session_experts == {}
    assert store.records() == []

    inside = tmp_path / "home" / "app"
    inside.mkdir(parents=True)
    created = await agent.new_session(cwd=str(inside))
    for call in (agent.load_session, agent.resume_session):
        with pytest.raises(RequestError) as excinfo:
            await call(cwd=str(outside), session_id=created.session_id)
        _refused(excinfo, outside)
    assert agent._sessions[created.session_id]["cwd"] == str(inside)
    assert [record["cwd"] for record in store.records()] == [str(inside)]


@pytest.mark.asyncio
async def test_v1_switch_to_an_expert_that_cannot_work_in_cwd_is_refused(tmp_path: Path) -> None:
    experts, project, _ops_home = _two_rooted_experts(tmp_path)
    agent, sid = await _v1(None, project, _Conn(), **experts)

    with pytest.raises(RequestError) as excinfo:
        await agent.set_config_option(config_id="expert", session_id=sid, value="ops")
    _refused(excinfo, project)
    assert agent._sessions[sid]["expert_id"] == "main"
    assert experts["session_store"].load(sid)["expertId"] == "main"


@pytest.mark.asyncio
async def test_v2_usage_chunk_becomes_a_usage_update(tmp_path: Path) -> None:
    class _WindowHarness(_Scripted):
        def _default_max_input_tokens(self) -> int:
            return 131072

    harness = _WindowHarness(
        [
            {"type": "token", "content": "ok"},
            {
                "type": "usage",
                "usage": {"input_tokens": 18346, "output_tokens": 2, "total_tokens": 18348, "cache_read_tokens": 100},
                "call_id": "model:1",
            },
        ],
    )
    agent, conn, sid = await _v2(harness, tmp_path)
    await agent.prompt(session_id=sid, prompt=_text("go"))
    await _idle(agent, sid)

    updates = [item for item in conn.dumps() if item["sessionUpdate"] == "usage_update"]
    assert len(updates) == 1
    # used = prompt size of the call, size = the expert's context window; cost is omitted.
    assert updates[0] == {"sessionUpdate": "usage_update", "used": 18346, "size": 131072}


@pytest.mark.asyncio
async def test_v2_usage_chunk_without_prompt_size_is_not_reported(tmp_path: Path) -> None:
    harness = _Scripted([{"type": "token", "content": "ok"}, {"type": "usage", "usage": {"output_tokens": 3}}])
    agent, conn, sid = await _v2(harness, tmp_path)
    await agent.prompt(session_id=sid, prompt=_text("go"))
    await _idle(agent, sid)
    assert "usage_update" not in conn.kinds()


@pytest.mark.asyncio
async def test_v2_session_setup_responses_carry_an_empty_available_commands_list(tmp_path: Path) -> None:
    agent, _conn, sid = await _v2(_Scripted([{"type": "token", "content": "ok"}]), tmp_path)
    created = await agent.new_session(cwd=str(tmp_path))
    assert created.available_commands == []

    resumed = await agent.resume_session(session_id=sid, cwd=str(tmp_path))
    assert resumed.available_commands == []


@pytest.mark.asyncio
async def test_v2_rejected_call_result_content_is_emitted_once(tmp_path: Path) -> None:
    # A rejected tool call's result can arrive more than once (the HITL resume echoes the
    # rejection message and the tool node reports it again). The client must see it once.
    harness = _Scripted(
        [{"type": "tool_call_chunk", "id": "call_x", "name": "execute", "args": "{}", "index": 0}, _APPROVAL],
        resumes=[
            [
                {"type": "tool_result", "messages": [_tool("call_x", "User rejected the tool call.")]},
                {"type": "tool_result", "messages": [_tool("call_x", "User rejected the tool call.")]},
            ]
        ],
    )
    agent, conn, sid = await _v2(harness, tmp_path, _Conn(["reject"]))
    await agent.prompt(session_id=sid, prompt=_text("build"))
    await _idle(agent, sid)

    tool_updates = conn.dumps()
    with_content = [
        item for item in tool_updates if item["sessionUpdate"] == "tool_call_update" and item.get("content")
    ]
    assert len(with_content) == 1
    statuses = [item.get("status") for item in tool_updates if item["sessionUpdate"] == "tool_call_update"]
    assert [status for status in statuses if status][-1] == "cancelled"


# --- v2 whole-message upserts ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_v2_emits_whole_message_upsert_when_a_text_run_ends(tmp_path: Path) -> None:
    harness = _Scripted(
        [
            {"type": "token", "content": "Let me "},
            {"type": "token", "content": "check."},
            {"type": "reasoning", "content": "think "},
            {"type": "reasoning", "content": "hard"},
            {"type": "tool_call_chunk", "id": "call_1", "name": "read_file", "args": '{"path":"a"}', "index": 0},
            {"type": "tool_result", "messages": [_tool("call_1", "body")]},
            {"type": "token", "content": "done"},
        ],
    )
    agent, conn, sid = await _v2(harness, tmp_path)
    await agent.prompt(session_id=sid, prompt=_text("go"))
    await _idle(agent, sid)

    wholes = [item for item in conn.dumps() if item["sessionUpdate"] in ("agent_message", "agent_thought")]
    chunks = [item for item in conn.dumps() if item["sessionUpdate"] in ("agent_message_chunk", "agent_thought_chunk")]
    # One upsert per finished run, carrying the run's full text, keyed by the chunks' messageId.
    assert [item["sessionUpdate"] for item in wholes] == ["agent_message", "agent_thought", "agent_message"]
    assert [item["content"][0]["text"] for item in wholes] == ["Let me check.", "think hard", "done"]
    chunk_ids = {item["messageId"] for item in chunks}
    assert {item["messageId"] for item in wholes} == chunk_ids
    # Each upsert is sent when its run ends: before the tool call that ended the first run,
    # and the last one when the turn's text ended (before the final idle state_update).
    kinds = conn.kinds()
    assert kinds.index("agent_message") < kinds.index("tool_call_update")
    assert kinds.index("agent_thought") < kinds.index("tool_call_update")
    assert kinds[-2] == "agent_message" and kinds[-1] == "state_update"


@pytest.mark.asyncio
async def test_v2_whole_message_upsert_is_not_emitted_for_an_empty_run(tmp_path: Path) -> None:
    harness = _Scripted([{"type": "tool_call_chunk", "id": "c", "name": "ls", "args": "{}", "index": 0}])
    agent, conn, sid = await _v2(harness, tmp_path)
    await agent.prompt(session_id=sid, prompt=_text("go"))
    await _idle(agent, sid)
    assert "agent_message" not in conn.kinds() and "agent_thought" not in conn.kinds()


# --- v2 subagent sessions ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_v2_task_tool_call_announces_a_child_session(tmp_path: Path) -> None:
    harness = _Scripted(
        [
            {
                "type": "tool_call_chunk",
                "id": "call_sub",
                "name": "task",
                "args": '{"subagent_type":"researcher","description":"find refs","prompt":"..."}',
                "index": 0,
            },
            {"type": "tool_result", "messages": [_tool("call_sub", "subagent finished: 3 refs")]},
        ],
    )
    agent, conn, sid = await _v2(harness, tmp_path)
    await agent.prompt(session_id=sid, prompt=_text("go"))
    await _idle(agent, sid)

    subs = [item for item in conn.dumps() if item["sessionUpdate"] == "subagent_update"]
    assert [item["state"]["state"] for item in subs] == ["running", "idle"]
    assert len({item["sessionId"] for item in subs}) == 1
    child = subs[0]["sessionId"]
    assert child != sid and child
    assert subs[0]["title"] == "find refs"
    # The child cannot be cancelled through ACP yet, so no capability marker is advertised.
    assert subs[0]["capabilities"] == {}
    assert subs[-1]["description"] == "subagent finished: 3 refs"
    # The tool call itself is still reported as a normal tool call, after the child is announced.
    kinds = conn.kinds()
    assert kinds.index("subagent_update") < kinds.index("tool_call_update")


@pytest.mark.asyncio
async def test_v2_non_task_tool_call_announces_no_child_session(tmp_path: Path) -> None:
    harness = _Scripted([{"type": "tool_call_chunk", "id": "c", "name": "read_file", "args": "{}", "index": 0}])
    agent, conn, sid = await _v2(harness, tmp_path)
    await agent.prompt(session_id=sid, prompt=_text("go"))
    await _idle(agent, sid)
    assert "subagent_update" not in conn.kinds()


# --- v2 compaction ------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_v2_compaction_summary_in_the_stream_becomes_compaction_update(tmp_path: Path) -> None:
    summary = SimpleNamespace(
        type="ai",
        content="Summary: the user asked to refactor calc.py; tests now pass.",
        additional_kwargs={"lc_source": "summarization"},
        id="sum_1",
    )
    harness = _Scripted(
        [
            {"type": "token", "content": "before"},
            {"type": "compaction", "summary": "Summary: the user asked to refactor calc.py; tests now pass."},
            {"type": "token", "content": "after"},
        ],
    )
    agent, conn, sid = await _v2(harness, tmp_path)
    await agent.prompt(session_id=sid, prompt=_text("go"))
    await _idle(agent, sid)

    kinds = conn.kinds()
    i = kinds.index("compaction_update")
    assert kinds[i + 1] == "compaction_summary_chunk"
    upd = conn.dumps()[i]
    assert upd["status"] == "completed" and upd["compactionId"]
    chunk = conn.dumps()[i + 1]
    assert chunk["compactionId"] == upd["compactionId"]
    assert chunk["content"]["text"].startswith("Summary: the user asked to refactor")
    assert summary.additional_kwargs["lc_source"] == "summarization"  # the marker the protocol keys on


@pytest.mark.asyncio
async def test_v2_subagent_title_is_filled_in_when_the_task_args_arrive_later(tmp_path: Path) -> None:
    # Providers stream the tool name first and the arguments afterwards, so the child
    # session is announced before its description exists; it must be updated once it does.
    harness = _Scripted(
        [
            {"type": "tool_call_chunk", "id": "call_sub", "name": "task", "args": "", "index": 0},
            {
                "type": "tool_call_chunk",
                "id": "call_sub",
                "name": "",
                "args": '{"subagent_type":"researcher","description":"find refs","prompt":"..."}',
                "index": 0,
            },
            {"type": "tool_result", "messages": [_tool("call_sub", "done")]},
        ],
    )
    agent, conn, sid = await _v2(harness, tmp_path)
    await agent.prompt(session_id=sid, prompt=_text("go"))
    await _idle(agent, sid)

    subs = [item for item in conn.dumps() if item["sessionUpdate"] == "subagent_update"]
    assert [(item["state"]["state"], item.get("title")) for item in subs] == [
        ("running", "subagent"),
        ("running", "find refs"),
        ("idle", None),
    ]
    assert len({item["sessionId"] for item in subs}) == 1
