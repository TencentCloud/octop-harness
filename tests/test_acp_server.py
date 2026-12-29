"""tests/test_acp_server.py — unit tests for ACP server helpers."""

from __future__ import annotations

from typing import Any, Protocol

import pytest
from acp import Agent
from acp.schema import InitializeResponse, NewSessionResponse

from octop_harness.acp.server import (
    ACP_AGENT_META_KEY,
    HarnessACPAgent,
    _acp_agent_cls,
    _chunk_to_updates,
    _extract_prompt_text,
    _StreamTracker,
    _tool_output_text,
    build_harness_acp_agent,
)


def test_extract_prompt_text_from_dict_blocks() -> None:
    assert _extract_prompt_text([{"type": "text", "text": "hello"}]) == "hello"
    assert _extract_prompt_text([{"text": "a"}, {"text": "b"}]) == "a\nb"


def test_stream_tracker_text_delta() -> None:
    tracker = _StreamTracker()
    assert tracker.delta_text("hello") == "hello"
    assert tracker.delta_text("hello world") == " world"


def test_chunk_to_updates_token() -> None:
    tracker = _StreamTracker()
    updates = _chunk_to_updates(
        {"type": "token", "content": "hi"},
        tracker,
        tool_name_buf={},
        tool_id_buf={},
    )
    assert len(updates) == 1


def test_tool_output_text_from_objects() -> None:
    class _Msg:
        content = "done"

    assert _tool_output_text([_Msg()]) == "done"


def test_acp_agent_mro_prefers_harness_implementation() -> None:
    """Protocol stubs must not shadow HarnessACPAgent (regression for null ACP replies)."""
    cls = _acp_agent_cls(object(), agent_id="agent-1")
    mro = cls.__mro__
    assert mro.index(HarnessACPAgent) < mro.index(Agent), (
        f"HarnessACPAgent must precede acp.Agent in MRO, got {[c.__name__ for c in mro]}"
    )


@pytest.mark.asyncio
async def test_protocol_before_impl_returns_none_documents_bug() -> None:
    """Pin why ``(Agent, HarnessACPAgent)`` is wrong: Protocol methods return None."""

    class _Iface(Protocol):
        async def initialize(self, protocol_version: int) -> object:
            """Protocol stub: the body is ``...``, so a protocol-first MRO returns None."""
            ...

    class _Impl:
        async def initialize(self, protocol_version: int) -> object:
            return {"protocolVersion": protocol_version}

    class _Broken(_Iface, _Impl):
        def __init__(self) -> None:
            _Impl.__init__(self)

    class _Fixed(_Impl, _Iface):
        def __init__(self) -> None:
            _Impl.__init__(self)

    assert await _Broken().initialize(1) is None
    assert await _Fixed().initialize(1) == {"protocolVersion": 1}


@pytest.mark.asyncio
async def test_build_harness_acp_agent_initialize_not_null() -> None:
    agent = build_harness_acp_agent(object(), agent_id="main")
    result = await agent.initialize(protocol_version=1)
    assert result is not None
    assert isinstance(result, InitializeResponse)
    assert result.protocol_version == 1
    assert result.agent_capabilities is not None
    assert result.agent_capabilities.load_session is True
    assert result.agent_info is not None
    assert result.agent_info.name == "octop"


@pytest.mark.asyncio
async def test_build_harness_acp_agent_new_session_returns_id() -> None:
    agent = build_harness_acp_agent(object(), agent_id="main")
    result = await agent.new_session(cwd="/tmp")
    assert result is not None
    assert isinstance(result, NewSessionResponse)
    assert isinstance(result.session_id, str) and result.session_id
    assert result.field_meta == {ACP_AGENT_META_KEY: "main"}


@pytest.mark.asyncio
async def test_build_harness_acp_agent_load_and_close_session() -> None:
    agent = build_harness_acp_agent(object(), agent_id="main")
    created = await agent.new_session(cwd="/work")
    loaded = await agent.load_session(cwd="/work", session_id=created.session_id)
    assert loaded is not None
    assert loaded.field_meta == {ACP_AGENT_META_KEY: "main"}
    closed = await agent.close_session(session_id=created.session_id)
    assert closed is not None


@pytest.mark.asyncio
async def test_wrong_mro_with_real_acp_agent_protocol_returns_null() -> None:
    """With the real ``acp.Agent`` Protocol, wrong base order yields null handshakes."""

    class _Broken(Agent, HarnessACPAgent):
        def __init__(self) -> None:
            HarnessACPAgent.__init__(self, object(), agent_id="x")

    broken = _Broken()
    assert await broken.initialize(protocol_version=1) is None
    assert await broken.new_session(cwd="/tmp") is None


def test_run_and_build_share_same_mro_factory() -> None:
    """Both public entry points must use the same implementation-first class factory."""
    build_cls = type(build_harness_acp_agent(object(), agent_id="a"))
    run_cls = _acp_agent_cls(object(), agent_id="a")
    assert build_cls.__mro__[1:] == run_cls.__mro__[1:]
    assert build_cls.__mro__.index(HarnessACPAgent) < build_cls.__mro__.index(Agent)


@pytest.mark.asyncio
async def test_prompt_empty_returns_end_turn_without_harness_stream() -> None:
    class _BoomHarness:
        def stream(self, *_a: Any, **_k: Any) -> Any:
            raise AssertionError("empty prompt must not call harness.stream")

    agent = build_harness_acp_agent(_BoomHarness(), agent_id="main")
    result = await agent.prompt(prompt=[], session_id="s1")
    assert result.stop_reason == "end_turn"


@pytest.mark.asyncio
async def test_acp_prompt_asks_before_resuming_a_tool() -> None:
    from acp.schema import AllowedOutcome, RequestPermissionResponse

    class _Harness:
        def __init__(self) -> None:
            self.resumed: list[object] = []

        async def stream(self, _request: object):
            yield {
                "type": "hitl_required",
                "request": {"action_requests": [{"name": "execute", "args": {"command": "ls"}, "id": "c1"}]},
            }

        async def resume_hitl(self, _thread: str, decisions: object):
            self.resumed.append(decisions)
            yield {"type": "token", "content": "done"}

        def cancel(self, _thread: str) -> None:
            return None

    class _Conn:
        async def request_permission(self, **_kwargs: object) -> RequestPermissionResponse:
            return RequestPermissionResponse(outcome=AllowedOutcome(option_id="allow"))

        async def session_update(self, **_kwargs: object) -> None:
            return None

    harness = _Harness()
    agent = HarnessACPAgent(harness, agent_id="main")
    agent.on_connect(_Conn())
    result = await agent.prompt(prompt=[{"type": "text", "text": "go"}], session_id="s1")
    assert result.stop_reason == "end_turn"
    assert harness.resumed == [[{"type": "approve"}]]


@pytest.mark.asyncio
async def test_acp_prompt_collects_every_parallel_approval() -> None:
    from acp.schema import AllowedOutcome, RequestPermissionResponse

    class _Harness:
        def __init__(self) -> None:
            self.resumed: list[object] = []
            self.asked: list[str] = []

        async def stream(self, _request: object):
            yield {
                "type": "hitl_required",
                "interrupt_id": "a" * 32,
                "request": {"action_requests": [{"name": "write_file", "args": {"file_path": "a"}, "id": "c1"}]},
            }
            yield {
                "type": "hitl_required",
                "interrupt_id": "a" * 32,
                "request": {"action_requests": [{"name": "write_file", "args": {"file_path": "a"}, "id": "c1"}]},
            }
            yield {
                "type": "hitl_required",
                "interrupt_id": "b" * 32,
                "request": {"action_requests": [{"name": "execute", "args": {"command": "ls"}, "id": "c2"}]},
            }

        async def resume_hitl(self, _thread: str, decisions: object):
            self.resumed.append(decisions)
            yield {"type": "token", "content": "done"}

        def cancel(self, _thread: str) -> None:
            return None

    class _Conn:
        async def request_permission(self, **kwargs: object) -> RequestPermissionResponse:
            tool_call = kwargs["tool_call"]
            harness.asked.append(str(getattr(tool_call, "title", "")))
            return RequestPermissionResponse(outcome=AllowedOutcome(option_id="allow"))

        async def session_update(self, **_kwargs: object) -> None:
            return None

    harness = _Harness()
    agent = HarnessACPAgent(harness, agent_id="main")
    agent.on_connect(_Conn())
    result = await agent.prompt(prompt=[{"type": "text", "text": "go"}], session_id="s1")
    assert result.stop_reason == "end_turn"
    assert harness.asked == ["write_file", "execute"]
    assert harness.resumed == [[{"type": "approve"}, {"type": "approve"}]]


@pytest.mark.asyncio
async def test_acp_prompt_enables_default_mcp_only_when_configured() -> None:
    from types import SimpleNamespace

    class _Harness:
        def __init__(self, defaults: list[str] | None) -> None:
            self.config = SimpleNamespace(mcp_default_servers=defaults)
            self.request: dict[str, Any] | None = None

        async def stream(self, request: dict[str, Any]):
            self.request = request
            if False:
                yield {}

    class _Conn:
        async def session_update(self, **_kwargs: object) -> None:
            return None

    bare = _Harness(None)
    agent = HarnessACPAgent(bare, agent_id="main")
    agent.on_connect(_Conn())
    await agent.prompt(prompt=[{"type": "text", "text": "go"}], session_id="s1")
    assert bare.request is not None
    assert "mcp_use_default" not in bare.request

    configured = _Harness(["docs"])
    agent = HarnessACPAgent(configured, agent_id="main")
    agent.on_connect(_Conn())
    await agent.prompt(prompt=[{"type": "text", "text": "go"}], session_id="s2")
    assert configured.request is not None
    assert configured.request["mcp_use_default"] is True


@pytest.mark.asyncio
async def test_acp_cancel_uses_the_session_harness() -> None:
    cancelled: list[str] = []

    class _Harness:
        def __init__(self, name: str) -> None:
            self.name = name

        def cancel(self, session_id: str) -> None:
            cancelled.append(f"{self.name}:{session_id}")

    first = _Harness("one")
    second = _Harness("two")

    async def bind(cwd: str) -> _Harness:
        return first if cwd == "/one" else second

    agent = HarnessACPAgent(None, agent_id="main", bind=bind)
    agent._sessions["s1"] = {"cwd": "/one"}
    agent._sessions["s2"] = {"cwd": "/two"}
    await agent._ready("s1")
    await agent._ready("s2")
    await agent.cancel("s1")
    assert cancelled == ["one:s1"]


@pytest.mark.asyncio
async def test_acp_resume_starts_a_fresh_tool_name() -> None:
    from acp.schema import AllowedOutcome, RequestPermissionResponse

    class _Harness:
        async def stream(self, _request: object):
            yield {"type": "tool_call_chunk", "index": 0, "name": "execute", "id": "c1", "args": "{}"}
            yield {
                "type": "hitl_required",
                "interrupt_id": "a" * 32,
                "request": {"action_requests": [{"name": "execute", "args": {"command": "ls"}, "id": "c1"}]},
            }

        async def resume_hitl(self, _thread: str, _decisions: object):
            yield {"type": "tool_call_chunk", "index": 0, "name": "write_file", "id": "c2", "args": "{}"}
            yield {"type": "token", "content": "done"}

        def cancel(self, _thread: str) -> None:
            return None

    titles: list[str] = []

    class _Conn:
        async def request_permission(self, **_kwargs: object) -> RequestPermissionResponse:
            return RequestPermissionResponse(outcome=AllowedOutcome(option_id="allow"))

        async def session_update(self, **kwargs: object) -> None:
            title = getattr(kwargs.get("update"), "title", None)
            if title:
                titles.append(str(title))

    agent = HarnessACPAgent(_Harness(), agent_id="main")
    agent.on_connect(_Conn())
    result = await agent.prompt(prompt=[{"type": "text", "text": "go"}], session_id="s1")
    assert result.stop_reason == "end_turn"
    assert titles == ["execute", "write_file"]
