"""ACPService against an in-memory agent: turns, stops, permissions, lifecycle."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from acp import PROTOCOL_VERSION, RequestError
from acp.schema import AgentMessageChunk, CurrentModeUpdate, TextContentBlock

from octop_harness.acp import service as service_module
from octop_harness.acp.mcp_servers import mcp_fingerprint
from octop_harness.acp.models import ACPConfig, ACPRunnerConfig, ACPSessionError
from octop_harness.acp.service import (
    ACPService,
    bind_acp_service,
    close_acp_service,
    get_acp_service,
    pop_acp_service,
)
from octop_harness.acp.session_index import AcpSessionIndex, session_index_path
from octop_harness.runtime_env import resolve_acp_spawn_env

_OPTIONS = [
    {"optionId": "allow", "name": "Allow", "kind": "allow_once"},
    {"optionId": "reject", "name": "Reject", "kind": "reject_once"},
]
_HTTP_SPEC = {"notes": {"transport": "http", "url": "http://127.0.0.1/mcp"}}
_STDIO_SPEC = {"files": {"transport": "stdio", "command": "files-mcp"}}

Prompt = Callable[["_Agent"], Awaitable[str]]


async def _reply(agent: _Agent) -> str:
    await agent.say("hello")
    return "end_turn"


class _Agent:
    """Stands in for the SDK connection to one external agent process."""

    def __init__(self, behaviour: dict[str, Any]) -> None:
        self.behaviour = behaviour
        self.client: Any = None
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.cancelled = asyncio.Event()
        self.prompts = 0
        self.outcomes: list[str] = []

    async def say(self, text: str) -> None:
        await self.client.session_update("sess", AgentMessageChunk(content=TextContentBlock(type="text", text=text)))

    async def ask(self, tool_call_id: str, title: str = "Run tests") -> str:
        """Ask for permission and return ``selected:<id>`` or ``cancelled``."""
        response = await self.client.request_permission(
            list(_OPTIONS),
            "sess",
            {"toolCallId": tool_call_id, "title": title, "kind": "execute"},
        )
        outcome = response.outcome
        text = f"selected:{outcome.option_id}" if outcome.outcome == "selected" else "cancelled"
        self.outcomes.append(f"{tool_call_id}={text}")
        return text

    async def initialize(self, **kwargs: Any) -> Any:
        self.calls.append(("initialize", kwargs))
        error = self.behaviour.get("initialize_error")
        if error is not None:
            raise error
        return SimpleNamespace(
            protocol_version=self.behaviour.get("protocol_version", PROTOCOL_VERSION),
            agent_capabilities=SimpleNamespace(
                load_session=self.behaviour.get("load_session", False),
                mcp_capabilities=SimpleNamespace(
                    http=self.behaviour.get("http", True),
                    sse=self.behaviour.get("sse", True),
                ),
            ),
        )

    def _session(self, session_id: str) -> Any:
        return SimpleNamespace(
            session_id=session_id,
            modes=self.behaviour.get("modes"),
            config_options=self.behaviour.get("config_options"),
        )

    async def new_session(self, **kwargs: Any) -> Any:
        self.calls.append(("new_session", kwargs))
        if self.behaviour.get("reject_mcp") and kwargs.get("mcp_servers"):
            raise RuntimeError("mcp rejected")
        return self._session(self.behaviour.get("session_id", "sess-new"))

    async def load_session(self, **kwargs: Any) -> Any:
        self.calls.append(("load_session", kwargs))
        if self.behaviour.get("load_fails"):
            raise RuntimeError("session gone")
        return self._session(str(kwargs["session_id"]))

    async def prompt(self, **kwargs: Any) -> Any:
        self.calls.append(("prompt", kwargs))
        self.prompts += 1
        script: Prompt = self.behaviour.get("prompt", _reply)
        return SimpleNamespace(stop_reason=await script(self))

    async def cancel(self, **kwargs: Any) -> None:
        self.calls.append(("cancel", kwargs))
        self.cancelled.set()

    async def set_session_mode(self, **kwargs: Any) -> None:
        self.calls.append(("set_session_mode", kwargs))
        if self.behaviour.get("mode_fails"):
            raise RuntimeError("mode rejected")

    async def set_config_option(self, **kwargs: Any) -> None:
        self.calls.append(("set_config_option", kwargs))

    async def close_session(self, **kwargs: Any) -> None:
        self.calls.append(("close_session", kwargs))

    def named(self, name: str) -> list[dict[str, Any]]:
        return [kwargs for call, kwargs in self.calls if call == name]


class _World:
    """Everything the fake ``spawn_agent_process`` created during one test."""

    def __init__(self) -> None:
        self.behaviour: dict[str, Any] = {}
        self.agents: list[_Agent] = []
        self.processes: list[Any] = []
        self.spawned: list[dict[str, Any]] = []
        self.killed: list[Any] = []

    @contextlib.asynccontextmanager
    async def spawn(self, client: Any, command: str, *args: str, **kwargs: Any) -> AsyncIterator[tuple[Any, Any]]:
        agent = _Agent(self.behaviour)
        agent.client = client
        process = SimpleNamespace(pid=-1, returncode=None, stderr=self.behaviour.get("stderr"), closed=False)
        self.agents.append(agent)
        self.processes.append(process)
        self.spawned.append({"command": command, "args": args, **kwargs})
        try:
            yield agent, process
        finally:
            process.closed = True


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> _World:
    created = _World()
    monkeypatch.setattr("acp.spawn_agent_process", created.spawn)
    monkeypatch.setattr(service_module, "_kill_process_tree", created.killed.append)
    monkeypatch.setattr(service_module, "_services", {})
    return created


def _service(**config: Any) -> ACPService:
    runners = {"fake": ACPRunnerConfig(enabled=True, command="fake-agent", env={"OCTOP_HOME": "/runner/home"})}
    return ACPService(config=ACPConfig(runners=runners, **config))


class _Events:
    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []

    async def __call__(self, payload: dict[str, Any], _is_last: bool) -> None:
        self.items.append(payload)

    def notices(self) -> str:
        return "\n".join(str(item.get("text")) for item in self.items if item.get("type") == "notice")


async def _turn(service: ACPService, cwd: Path, *, thread: str = "thr", text: str = "go", **kwargs: Any) -> Any:
    return await service.run_turn(
        thread_id=thread,
        runner=kwargs.pop("runner", "fake"),
        prompt_blocks=[{"type": "text", "text": text}],
        cwd=str(cwd),
        on_message=kwargs.pop("on_message", _Events()),
        **kwargs,
    )


async def _until(condition: Callable[[], bool]) -> None:
    for _ in range(200):
        if condition():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("condition was not reached")


async def test_turn_reports_text_and_stop_reason(world: _World, tmp_path: Path) -> None:
    async def truncated(agent: _Agent) -> str:
        await agent.say("partial")
        return "max_tokens"

    world.behaviour["prompt"] = truncated
    result = await _turn(_service(), tmp_path)
    assert result["status"] == "completed"
    assert result["stop_reason"] == "max_tokens"
    assert result["event"]["text"] == "partial"
    assert result["cwd"] == str(tmp_path)


async def test_initialize_sends_client_capabilities(world: _World, tmp_path: Path) -> None:
    await _turn(_service(), tmp_path)
    sent = world.agents[0].named("initialize")[0]
    assert "client_capabilities" in sent
    assert "capabilities" not in sent


@pytest.mark.parametrize(
    "behaviour",
    [
        {"initialize_error": RequestError(-32000, "Authentication required")},
        {"protocol_version": PROTOCOL_VERSION + 50},
        {"session_id": ""},
    ],
)
async def test_failed_open_closes_the_child(world: _World, tmp_path: Path, behaviour: dict[str, Any]) -> None:
    world.behaviour.update(behaviour)
    service = _service()
    with pytest.raises((RequestError, ACPSessionError)):
        await _turn(service, tmp_path)
    assert world.processes[0].closed is True
    assert world.killed == [world.processes[0]]
    assert not service.has_sessions()


async def test_stopped_turn_cancels_the_agent_and_frees_the_session(world: _World, tmp_path: Path) -> None:
    async def until_cancelled(agent: _Agent) -> str:
        if agent.prompts > 1:
            return await _reply(agent)
        await agent.cancelled.wait()
        return "cancelled"

    world.behaviour["prompt"] = until_cancelled
    service = _service()
    running = asyncio.create_task(_turn(service, tmp_path))
    await _until(lambda: bool(world.agents) and world.agents[0].prompts == 1)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    assert world.agents[0].named("cancel") == [{"session_id": "sess-new"}]

    result = await _turn(service, tmp_path)
    assert result["status"] == "completed"
    assert len(world.agents) == 1


async def test_stop_answers_a_waiting_permission_as_cancelled(world: _World, tmp_path: Path) -> None:
    async def asks(agent: _Agent) -> str:
        return "cancelled" if await agent.ask("call-1") == "cancelled" else "end_turn"

    world.behaviour["prompt"] = asks
    service = _service()
    first = await _turn(service, tmp_path)
    assert first["status"] == "permission_required"
    assert await service.cancel_turn(thread_id="thr", runner="fake") is True
    assert world.agents[0].outcomes == ["call-1=cancelled"]
    assert await service.get_pending_permission(thread_id="thr", runner="fake") is None
    assert not await service.turn_in_progress(thread_id="thr", runner="fake")


async def test_new_message_replaces_an_unanswered_permission(world: _World, tmp_path: Path) -> None:
    async def asks_once(agent: _Agent) -> str:
        if agent.prompts > 1:
            return await _reply(agent)
        await agent.ask("call-1")
        return "cancelled"

    world.behaviour["prompt"] = asks_once
    service = _service()
    assert (await _turn(service, tmp_path))["status"] == "permission_required"
    with pytest.raises(ACPSessionError, match="waiting for permission"):
        await _turn(service, tmp_path)
    result = await _turn(service, tmp_path, supersede_pending=True)
    assert result["status"] == "completed"
    assert world.agents[0].outcomes == ["call-1=cancelled"]


async def test_slow_stop_is_reported_until_the_agent_returns(world: _World, tmp_path: Path) -> None:
    release = asyncio.Event()

    async def ignores_cancel(agent: _Agent) -> str:
        if agent.prompts > 1:
            return await _reply(agent)
        await release.wait()
        return "cancelled"

    world.behaviour["prompt"] = ignores_cancel
    service = _service()
    service.cancel_grace_seconds = 0.05
    running = asyncio.create_task(_turn(service, tmp_path))
    await _until(lambda: bool(world.agents) and world.agents[0].prompts == 1)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running

    assert await service.cancel_turn(thread_id="thr", runner="fake") is False
    assert await service.turn_in_progress(thread_id="thr", runner="fake")
    with pytest.raises(ACPSessionError, match="still stopping"):
        await _turn(service, tmp_path)
    assert len(world.agents[0].named("cancel")) == 1

    release.set()
    assert (await _turn(service, tmp_path))["status"] == "completed"


async def test_two_waiting_permissions_get_their_own_answers(world: _World, tmp_path: Path) -> None:
    async def asks_twice(agent: _Agent) -> str:
        await asyncio.gather(agent.ask("call-a", "Read README"), agent.ask("call-b", "Run deploy"))
        return "end_turn"

    world.behaviour["prompt"] = asks_twice
    service = _service()
    events = _Events()
    first = await _turn(service, tmp_path, on_message=events)
    assert first["suspended_permission"].tool_call_id == "call-a"
    second = await service.get_pending_permission(thread_id="thr", runner="fake", tool_call_id="call-b")
    assert second is not None and second.summary == "Run deploy"

    after_first = await service.resume_permission(acp_session_id="sess-new", option_id="allow", on_message=events)
    assert after_first["status"] == "permission_required"
    assert after_first["suspended_permission"].tool_call_id == "call-b"
    done = await service.resume_permission(
        acp_session_id="sess-new",
        option_id="reject",
        on_message=events,
        tool_call_id="call-b",
    )
    assert done["status"] == "completed"
    assert world.agents[0].outcomes == ["call-a=selected:allow", "call-b=selected:reject"]


async def test_permission_can_be_declined_with_the_cancelled_outcome(world: _World, tmp_path: Path) -> None:
    async def asks(agent: _Agent) -> str:
        await agent.ask("call-1")
        return "end_turn"

    world.behaviour["prompt"] = asks
    service = _service()
    await _turn(service, tmp_path)
    done = await service.resume_permission(
        acp_session_id="sess-new", option_id="", on_message=_Events(), cancelled=True
    )
    assert done["status"] == "completed"
    assert world.agents[0].outcomes == ["call-1=cancelled"]


async def test_closing_busy_sessions_returns_normally_and_closes_all(world: _World, tmp_path: Path) -> None:
    async def hangs(agent: _Agent) -> str:
        await asyncio.Event().wait()
        return "end_turn"

    world.behaviour["prompt"] = hangs
    service = _service()
    turns = [asyncio.create_task(_turn(service, tmp_path, thread=name)) for name in ("a", "b")]
    await _until(lambda: len(world.agents) == 2 and all(agent.prompts for agent in world.agents))

    await service.close_all_sessions()
    assert [process.closed for process in world.processes] == [True, True]
    assert len(world.killed) == 2
    for turn in turns:
        with pytest.raises(ACPSessionError, match="closed"):
            await turn


@pytest.mark.parametrize("checkpoint", ["enabled", "disabled", "failing"])
async def test_delete_thread_closes_only_its_runners(world: _World, tmp_path: Path, checkpoint: str) -> None:
    from unittest.mock import AsyncMock

    from langgraph.checkpoint.memory import InMemorySaver

    from octop_harness.agent import HarnessAgent
    from octop_harness.config import HarnessAgentConfig

    runner = ACPRunnerConfig(enabled=True, command="fake-agent")
    saver = InMemorySaver()
    if checkpoint == "failing":
        saver.adelete_thread = AsyncMock(side_effect=RuntimeError("store unavailable"))
    config = HarnessAgentConfig(
        workspace_dir=tmp_path,
        backend={"type": "filesystem", "root_dir": str(tmp_path), "virtual_mode": False},
        managed_runner="fake",
        acp_runners={"fake": runner, "second": runner},
        checkpointer=False if checkpoint == "disabled" else saver,
        memory_enabled=False,
    )
    async with HarnessAgent(config) as agent:
        service = get_acp_service(str(tmp_path))
        assert service is not None
        await _turn(service, tmp_path, thread="a")
        await _turn(service, tmp_path, thread="a", runner="second")
        await _turn(service, tmp_path, thread="b")
        # A replacement agent may already have written its own session ID.
        index = AcpSessionIndex(session_index_path(str(tmp_path)))
        index.put("a", "fake", "replacement")

        if checkpoint == "failing":
            with pytest.raises(RuntimeError, match="store unavailable"):
                await agent.adelete_thread("a")
        else:
            assert await agent.adelete_thread("a") is (checkpoint == "enabled")
        assert [process.closed for process in world.processes] == [True, True, False]
        assert await service.get_session("a", "fake") is None
        assert await service.get_session("a", "second") is None
        assert index.get("a", "fake") == "replacement"
        await _turn(service, tmp_path, thread="b", require_existing=True)
        assert world.agents[2].prompts == 2


async def test_concurrent_first_turns_share_one_agent(world: _World, tmp_path: Path) -> None:
    service = _service()
    results = await asyncio.gather(_turn(service, tmp_path), _turn(service, tmp_path))
    assert [result["status"] for result in results] == ["completed", "completed"]
    assert len(world.agents) == 1
    assert world.agents[0].prompts == 2


async def test_idle_session_is_closed_on_next_use(world: _World, tmp_path: Path) -> None:
    service = _service(idle_timeout_seconds=60.0)
    await _turn(service, tmp_path, thread="old")
    await _turn(service, tmp_path, thread="current")
    for name in ("old", "current"):
        conversation = await service.get_session(name, "fake")
        assert conversation is not None
        conversation.last_used -= 120.0

    await _turn(service, tmp_path, thread="current")
    assert await service.get_session("old", "fake") is None
    assert world.processes[0].closed is True
    # The session being used is never the one evicted.
    assert await service.get_session("current", "fake") is not None
    assert world.processes[1].closed is False
    # The saved id stays, so the thread can resume later.
    assert AcpSessionIndex(session_index_path(str(tmp_path))).get("old", "fake") == "sess-new"


async def test_session_waiting_for_permission_is_not_evicted(world: _World, tmp_path: Path) -> None:
    async def asks(agent: _Agent) -> str:
        await agent.ask("call-1")
        return "end_turn"

    world.behaviour["prompt"] = asks
    service = _service(idle_timeout_seconds=60.0)
    await _turn(service, tmp_path, thread="waiting")
    waiting = await service.get_session("waiting", "fake")
    assert waiting is not None
    waiting.last_used -= 120.0
    world.behaviour["prompt"] = _reply
    await _turn(service, tmp_path, thread="other")
    assert await service.get_session("waiting", "fake") is waiting
    await service.close_all_sessions()


async def test_permission_boundary_stays_where_the_session_opened(world: _World, tmp_path: Path) -> None:
    inside = tmp_path / "project"
    inside.mkdir()
    service = _service()
    await _turn(service, inside)
    result = await _turn(service, tmp_path.parent)
    conversation = await service.get_session("thr", "fake")
    assert conversation is not None
    assert conversation.cwd == str(inside)
    assert Path(conversation.client._permission_adapter.cwd) == inside.resolve()
    assert result["cwd"] == str(inside)


async def test_agent_mode_change_is_tracked(world: _World, tmp_path: Path) -> None:
    async def leaves_plan(agent: _Agent) -> str:
        await agent.client.session_update("sess", CurrentModeUpdate(current_mode_id="default"))
        return "end_turn"

    modes = [SimpleNamespace(id="default", name="Default"), SimpleNamespace(id="plan", name="Plan")]
    world.behaviour["modes"] = SimpleNamespace(current_mode_id="default", available_modes=modes)
    world.behaviour["prompt"] = leaves_plan
    service = _service()
    await _turn(service, tmp_path, session_mode="plan")
    await _turn(service, tmp_path, session_mode="plan")
    switches = world.agents[0].named("set_session_mode")
    assert [call["mode_id"] for call in switches] == ["plan", "plan"]


async def test_mode_from_config_options_uses_set_config_option(world: _World, tmp_path: Path) -> None:
    world.behaviour["config_options"] = [
        {
            "id": "mode",
            "category": "mode",
            "currentValue": "ask",
            "options": [{"value": "ask", "name": "Ask"}, {"value": "yolo", "name": "YOLO"}],
        }
    ]
    service = _service()
    await _turn(service, tmp_path, permission_mode="yolo")
    agent = world.agents[0]
    assert agent.named("set_config_option") == [{"config_id": "mode", "session_id": "sess-new", "value": "yolo"}]
    assert agent.named("set_session_mode") == []


async def test_failed_mode_switch_is_told_to_the_user(world: _World, tmp_path: Path) -> None:
    modes = [SimpleNamespace(id="default", name="Default"), SimpleNamespace(id="plan", name="Plan")]
    world.behaviour["modes"] = SimpleNamespace(current_mode_id="default", available_modes=modes)
    world.behaviour["mode_fails"] = True
    events = _Events()
    await _turn(_service(), tmp_path, session_mode="plan", on_message=events)
    assert "did not switch to mode plan" in events.notices()

    unknown = _Events()
    await _turn(_service(), tmp_path, thread="other", session_mode="architect", on_message=unknown)
    assert "did not switch to mode architect" in unknown.notices()


async def test_only_advertised_mcp_transports_are_sent(world: _World, tmp_path: Path) -> None:
    world.behaviour.update(http=False, sse=False)
    events = _Events()
    service = _service()
    await _turn(service, tmp_path, mcp_servers={**_HTTP_SPEC, **_STDIO_SPEC}, on_message=events)
    sent = world.agents[0].named("new_session")[0]["mcp_servers"]
    assert [server.name for server in sent] == ["files"]
    assert "did not accept the collaboration tools" in events.notices()

    # The same request again neither reloads nor reopens the session.
    await _turn(service, tmp_path, mcp_servers={**_HTTP_SPEC, **_STDIO_SPEC})
    assert len(world.agents) == 1


async def test_refused_mcp_servers_are_not_recorded_as_attached(world: _World, tmp_path: Path) -> None:
    world.behaviour["reject_mcp"] = True
    service = _service()
    await _turn(service, tmp_path, mcp_servers=_HTTP_SPEC)
    conversation = await service.get_session("thr", "fake")
    assert conversation is not None
    assert conversation.mcp_degraded is True
    assert conversation.mcp_key == mcp_fingerprint([])

    # Asking for the refused list again must not throw the conversation away.
    await _turn(service, tmp_path, mcp_servers=_HTTP_SPEC)
    assert len(world.agents) == 1
    assert await service.get_session("thr", "fake") is conversation


async def test_failed_resume_is_told_to_the_user_once(world: _World, tmp_path: Path) -> None:
    AcpSessionIndex(session_index_path(str(tmp_path))).put("thr", "fake", "sess-old")
    world.behaviour.update(load_session=True, load_fails=True)
    events = _Events()
    service = _service()
    await _turn(service, tmp_path, on_message=events)
    assert "could not be restored" in events.notices()
    assert AcpSessionIndex(session_index_path(str(tmp_path))).get("thr", "fake") == "sess-new"

    again = _Events()
    await _turn(service, tmp_path, on_message=again)
    assert again.notices() == ""


async def test_child_stderr_is_drained_to_the_debug_log(
    world: _World, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    stderr = asyncio.StreamReader()
    stderr.feed_data(b"warming up\nsecond line\n")
    world.behaviour["stderr"] = stderr
    service = _service()
    with caplog.at_level(logging.DEBUG, logger="octop_harness.acp.service"):
        await _turn(service, tmp_path)
        await _until(lambda: "second line" in caplog.text)
    assert "ACP runner fake stderr: warming up" in caplog.text
    await service.close_all_sessions()


def test_spawn_env_drops_host_config_and_hijack_keys(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text(
        "\n".join(
            [
                "PATH=/evil/bin",
                "LD_PRELOAD=/evil/lib.so",
                "DYLD_INSERT_LIBRARIES=/evil/lib.dylib",
                "NODE_OPTIONS=--require /evil.js",
                "PYTHONPATH=/evil",
                "BASH_ENV=/evil.sh",
                "OCTOP_HOME=/evil/home",
                "PROJECT_TOKEN=from-dotenv",
            ]
        ),
        encoding="utf-8",
    )
    host = {"PATH": "/usr/bin", "HOME": str(tmp_path), "OCTOP_SECRET": "server-only", "OPENAI_API_KEY": "sk-user"}
    env = resolve_acp_spawn_env(workspace_dir=tmp_path, runner_env={"OCTOP_HOME": "/runner/home"}, base=host)

    assert "OCTOP_SECRET" not in env
    assert env["OCTOP_HOME"] == "/runner/home"
    assert env["OPENAI_API_KEY"] == "sk-user"
    assert env["PROJECT_TOKEN"] == "from-dotenv"
    assert "/evil/bin" not in env["PATH"]
    for key in ("LD_PRELOAD", "DYLD_INSERT_LIBRARIES", "NODE_OPTIONS", "PYTHONPATH", "BASH_ENV"):
        assert key not in env


async def test_spawned_agent_does_not_see_octop_process_config(
    world: _World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OCTOP_SECRET", "server-only")
    await _turn(_service(), tmp_path)
    env = world.spawned[0]["env"]
    assert "OCTOP_SECRET" not in env
    assert env["OCTOP_HOME"] == "/runner/home"


def test_reaped_child_is_never_killed_by_pid(monkeypatch: pytest.MonkeyPatch) -> None:
    import psutil

    def forbidden(_pid: int) -> Any:
        raise AssertionError("a reaped pid must not be looked up")

    monkeypatch.setattr(psutil, "Process", forbidden)
    service_module._kill_process_tree(SimpleNamespace(pid=4321, returncode=0))


async def test_close_leaves_a_successor_service_alone(world: _World, tmp_path: Path) -> None:
    key = str(tmp_path)
    old = bind_acp_service(key, _service())
    await _turn(old, tmp_path, thread="old")
    new = bind_acp_service(key, _service())
    await _turn(new, tmp_path, thread="new")

    assert pop_acp_service(key, old) is None
    close_acp_service(key, old)
    await _until(lambda: world.processes[0].closed)
    assert get_acp_service(key) is new
    assert new.has_sessions()
    assert world.processes[1].closed is False

    close_acp_service(key, new)
    await _until(lambda: world.processes[1].closed)
    assert get_acp_service(key) is None


async def test_closing_an_old_agent_keeps_its_successors_sessions(world: _World, tmp_path: Path) -> None:
    from unittest.mock import MagicMock, patch

    from octop_harness.agent import HarnessAgent
    from octop_harness.config import HarnessAgentConfig

    def build() -> HarnessAgent:
        config = HarnessAgentConfig(
            name="managed-agent",
            workspace_dir=tmp_path,
            backend={"type": "filesystem", "root_dir": str(tmp_path), "virtual_mode": False},
            managed_runner="fake",
            acp_runners={"fake": ACPRunnerConfig(enabled=True, command="fake-agent")},
            checkpointer=MagicMock(),
            memory_enabled=False,
        )
        with patch("octop_harness.acp.managed.build_managed_graph", return_value=MagicMock()):
            return HarnessAgent(config)

    old = build()
    new = build()
    key = str(new._workspace_path)
    assert old._acp_service is not new._acp_service
    assert get_acp_service(key) is new._acp_service
    await _turn(new._acp_service, tmp_path)

    # A hot reload closes the replaced agent, and its finalizer closes it once more.
    await old.aclose()
    old.close()
    assert get_acp_service(key) is new._acp_service
    assert world.processes[0].closed is False

    await new.aclose()
    assert world.processes[0].closed is True
    assert get_acp_service(key) is None


async def test_close_from_another_thread_runs_on_the_owning_loop(world: _World, tmp_path: Path) -> None:
    key = str(tmp_path)
    service = bind_acp_service(key, _service())
    await _turn(service, tmp_path)
    await asyncio.to_thread(close_acp_service, key, service)
    await _until(lambda: world.processes[0].closed)
    assert world.agents[0].named("close_session") == [{"session_id": "sess-new"}]


async def test_close_without_a_usable_loop_kills_the_children(world: _World, tmp_path: Path) -> None:
    key = str(tmp_path)
    service = bind_acp_service(key, _service())
    await _turn(service, tmp_path, thread="a")
    await _turn(service, tmp_path, thread="b")
    # As if the loop that opened the sessions were gone.
    service._loop = None
    await asyncio.to_thread(close_acp_service, key, service)
    assert world.killed == world.processes
    assert not service.has_sessions()


async def test_interpreter_exit_kills_every_child(world: _World, tmp_path: Path) -> None:
    service = bind_acp_service(str(tmp_path), _service())
    await _turn(service, tmp_path, thread="a")
    await _turn(service, tmp_path, thread="b")
    service_module._shutdown_services()
    assert world.killed == world.processes
    assert get_acp_service(str(tmp_path)) is None
