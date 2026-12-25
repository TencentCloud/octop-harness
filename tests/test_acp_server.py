"""tests/test_acp_server.py — unit tests for ACP server helpers."""

from __future__ import annotations

import asyncio
from pathlib import Path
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


def _texts(updates: list[Any]) -> str:
    return "".join(update.content.text for update in updates if hasattr(update, "content") and update.content)


def test_token_chunks_are_appended_as_deltas() -> None:
    tracker = _StreamTracker()
    updates: list[Any] = []
    # Repeated and prefix-sharing deltas must all survive.
    for token in ["ha", "ha", "\n", "\n", " the", " there"]:
        updates += _chunk_to_updates({"type": "token", "content": token}, tracker)
    assert _texts(updates) == "haha\n\n the there"


def test_sequential_tool_calls_keep_their_own_name_and_input() -> None:
    tracker = _StreamTracker()
    chunks = [
        {"type": "tool_call_chunk", "id": "call_1", "name": "read_file", "args": '{"pa', "index": 0},
        {"type": "tool_call_chunk", "id": "", "name": "", "args": 'th":"a.txt"}', "index": 0},
        {"type": "tool_result", "messages": [{"type": "tool", "tool_call_id": "call_1", "content": "body"}]},
        {"type": "tool_call_chunk", "id": "call_2", "name": "write_file", "args": "{}", "index": 0},
        {"type": "tool_result", "messages": [{"type": "tool", "tool_call_id": "call_2", "content": "ok"}]},
    ]
    updates: list[Any] = []
    for chunk in chunks:
        updates += _chunk_to_updates(chunk, tracker)
    starts = [update for update in updates if update.session_update == "tool_call"]
    assert [(item.tool_call_id, item.title, item.kind) for item in starts] == [
        ("call_1", "read_file", "read"),
        ("call_2", "write_file", "edit"),
    ]
    inputs = [update.raw_input for update in updates if update.model_fields_set >= {"raw_input"}]
    assert inputs == [{"path": "a.txt"}, {}]
    done = [update.tool_call_id for update in updates if getattr(update, "status", None) == "completed"]
    assert done == ["call_1", "call_2"]


def test_one_result_chunk_completes_every_parallel_call() -> None:
    tracker = _StreamTracker()
    chunks = [
        {"type": "tool_call_chunk", "id": "call_a", "name": "read_file", "args": "{}", "index": 0},
        {"type": "tool_call_chunk", "id": "call_b", "name": "grep", "args": "{}", "index": 1},
        {
            "type": "tool_result",
            "messages": [
                {"type": "tool", "tool_call_id": "call_a", "content": "A-out"},
                {"type": "tool", "tool_call_id": "call_b", "content": "B-out", "status": "error"},
            ],
        },
    ]
    updates: list[Any] = []
    for chunk in chunks:
        updates += _chunk_to_updates(chunk, tracker)
    results = {
        update.tool_call_id: (update.status, update.content[0].content.text)
        for update in updates
        if getattr(update, "content", None) and update.session_update == "tool_call_update"
    }
    assert results == {"call_a": ("completed", "A-out"), "call_b": ("failed", "B-out")}


def test_chunk_to_updates_token() -> None:
    tracker = _StreamTracker()
    updates = _chunk_to_updates(
        {"type": "token", "content": "hi"},
        tracker,
        tool_name_buf={},
        tool_id_buf={},
    )
    assert len(updates) == 1


def test_message_text_flattens_content_blocks() -> None:
    from octop_harness.acp.server import _message_text

    assert _message_text("plain") == "plain"
    assert _message_text([{"text": "a"}, {"text": "b"}]) == "a\nb"
    assert _message_text(None) == ""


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
async def test_protocol_before_impl_returns_none_documents_bug(tmp_path: Path) -> None:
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
async def test_build_harness_acp_agent_initialize_not_null(tmp_path: Path) -> None:
    agent = build_harness_acp_agent(object(), agent_id="main")
    result = await agent.initialize(protocol_version=1)
    assert result is not None
    assert isinstance(result, InitializeResponse)
    assert result.protocol_version == 1
    assert result.agent_capabilities is not None
    assert result.agent_capabilities.load_session is True
    assert result.agent_capabilities.session_capabilities is not None
    assert result.agent_capabilities.session_capabilities.close is not None
    assert result.agent_capabilities.session_capabilities.resume is not None
    assert result.agent_capabilities.session_capabilities.list is not None
    assert result.agent_info is not None
    assert result.agent_info.name == "octop"

    from acp import PROTOCOL_VERSION

    unsupported = await agent.initialize(protocol_version=65535)
    assert unsupported.protocol_version == PROTOCOL_VERSION


@pytest.mark.asyncio
async def test_build_harness_acp_agent_new_session_returns_id(tmp_path: Path) -> None:
    agent = build_harness_acp_agent(object(), agent_id="main")
    result = await agent.new_session(cwd=str(tmp_path))
    assert result is not None
    assert isinstance(result, NewSessionResponse)
    assert isinstance(result.session_id, str) and result.session_id
    assert result.field_meta == {ACP_AGENT_META_KEY: "main"}


@pytest.mark.asyncio
async def test_build_harness_acp_agent_load_and_close_session(tmp_path: Path) -> None:
    agent = build_harness_acp_agent(object(), agent_id="main")
    created = await agent.new_session(cwd=str(tmp_path))
    loaded = await agent.load_session(cwd=str(tmp_path), session_id=created.session_id)
    assert loaded is not None
    assert loaded.field_meta == {ACP_AGENT_META_KEY: "main"}
    closed = await agent.close_session(session_id=created.session_id)
    assert closed is not None


@pytest.mark.asyncio
async def test_resume_and_list_sessions(tmp_path: Path) -> None:
    agent = build_harness_acp_agent(object(), agent_id="main")
    created = await agent.new_session(cwd=str(tmp_path))
    resumed = await agent.resume_session(cwd=str(tmp_path), session_id=created.session_id)
    assert resumed is not None
    assert resumed.field_meta == {ACP_AGENT_META_KEY: "main"}
    listed = await agent.list_sessions()
    assert any(item.session_id == created.session_id for item in listed.sessions)

    await agent.close_session(session_id=created.session_id)
    cold = await agent.resume_session(cwd=str(tmp_path), session_id=created.session_id)
    assert cold is not None
    listed = await agent.list_sessions()
    assert any(item.session_id == created.session_id for item in listed.sessions)


@pytest.mark.asyncio
async def test_load_session_replays_history_via_session_update(tmp_path: Path) -> None:
    class _Msg:
        def __init__(self, type_: str, content: str) -> None:
            self.type = type_
            self.content = content

    class _Harness:
        async def aget_history(self, thread_id: str, *, limit: int | None = 50) -> list[Any]:
            assert thread_id == "sess-replay-1"
            assert limit is None
            return [
                _Msg("human", "hello"),
                _Msg("ai", "world"),
                _Msg("tool", "skip-me"),
            ]

    class _Conn:
        def __init__(self) -> None:
            self.updates: list[Any] = []

        async def session_update(self, *, session_id: str, update: Any) -> None:
            self.updates.append((session_id, type(update).__name__))

    agent = build_harness_acp_agent(_Harness(), agent_id="main")
    conn = _Conn()
    agent.on_connect(conn)
    await agent.load_session(cwd=str(tmp_path), session_id="sess-replay-1")
    kinds = [name for _sid, name in conn.updates]
    assert kinds == ["UserMessageChunk", "AgentMessageChunk"]


@pytest.mark.asyncio
async def test_wrong_mro_with_real_acp_agent_protocol_returns_null(tmp_path: Path) -> None:
    """With the real ``acp.Agent`` Protocol, wrong base order yields null handshakes."""

    class _Broken(Agent, HarnessACPAgent):
        def __init__(self) -> None:
            HarnessACPAgent.__init__(self, object(), agent_id="x")

    broken = _Broken()
    assert await broken.initialize(protocol_version=1) is None
    assert await broken.new_session(cwd=str(tmp_path)) is None


def test_run_and_build_share_same_mro_factory() -> None:
    """Both public entry points must use the same implementation-first class factory."""
    build_cls = type(build_harness_acp_agent(object(), agent_id="a"))
    run_cls = _acp_agent_cls(object(), agent_id="a")
    assert build_cls.__mro__[1:] == run_cls.__mro__[1:]
    assert build_cls.__mro__.index(HarnessACPAgent) < build_cls.__mro__.index(Agent)


@pytest.mark.asyncio
async def test_prompt_empty_returns_end_turn_without_harness_stream(tmp_path: Path) -> None:
    class _BoomHarness:
        def stream(self, *_a: Any, **_k: Any) -> Any:
            raise AssertionError("empty prompt must not call harness.stream")

    agent = build_harness_acp_agent(_BoomHarness(), agent_id="main")
    created = await agent.new_session(cwd=str(tmp_path))
    result = await agent.prompt(prompt=[], session_id=created.session_id)
    assert result.stop_reason == "end_turn"


@pytest.mark.asyncio
async def test_prompt_unknown_session_raises_invalid_params(tmp_path: Path) -> None:
    from acp import RequestError

    agent = build_harness_acp_agent(object(), agent_id="main")
    with pytest.raises(RequestError) as excinfo:
        await agent.prompt(prompt=[{"type": "text", "text": "hi"}], session_id="missing")
    assert excinfo.value.code == -32602


@pytest.mark.asyncio
async def test_prompt_cancel_returns_cancelled(tmp_path: Path) -> None:
    started = asyncio.Event()

    class _Harness:
        async def stream(self, request: dict[str, Any]) -> Any:
            started.set()
            for _ in range(40):
                await asyncio.sleep(0.05)
                yield {"type": "token", "content": "."}

    agent = build_harness_acp_agent(_Harness(), agent_id="main")
    created = await agent.new_session(cwd=str(tmp_path))

    async def _cancel() -> None:
        await started.wait()
        await agent.cancel(session_id=created.session_id)

    cancel_task = asyncio.create_task(_cancel())
    result = await agent.prompt(
        prompt=[{"type": "text", "text": "hi"}],
        session_id=created.session_id,
    )
    await cancel_task
    assert result.stop_reason == "cancelled"


def _two_experts() -> tuple[list[Any], dict[str, Any]]:
    from octop_harness.acp.server import ACPExpertOption

    experts = [
        ACPExpertOption(value="main", name="Main", description="default"),
        ACPExpertOption(value="ops", name="Ops"),
    ]
    return experts, {"main": object(), "ops": object()}


@pytest.mark.asyncio
async def test_multi_expert_new_session_advertises_config_options(tmp_path: Path) -> None:
    from octop_harness.acp.server import ACP_EXPERT_CATEGORY, ACP_EXPERT_CONFIG_ID

    experts, harnesses = _two_experts()
    agent = build_harness_acp_agent(
        harnesses["main"],
        agent_id="main",
        experts=experts,
        resolve_harness=harnesses.__getitem__,
    )
    result = await agent.new_session(cwd=str(tmp_path))
    assert result.config_options is not None
    option = result.config_options[0]
    assert option.id == ACP_EXPERT_CONFIG_ID
    assert option.category == ACP_EXPERT_CATEGORY
    assert option.current_value == "main"
    assert [item.value for item in option.options] == ["main", "ops"]
    assert result.field_meta == {ACP_AGENT_META_KEY: "main"}


@pytest.mark.asyncio
async def test_multi_expert_set_config_option_switches_harness(tmp_path: Path) -> None:
    from acp import RequestError
    from acp.schema import SetSessionConfigOptionResponse

    from octop_harness.acp.server import ACP_EXPERT_CONFIG_ID

    experts, _unused = _two_experts()
    seen: list[str] = []

    class _Harness:
        async def stream(self, request: dict[str, Any]) -> Any:
            seen.append(str(request.get("agent_id")))
            seen.append(str(request.get("thread_id")))
            if False:  # pragma: no cover - keep this an async generator
                yield {}

    live = {"main": _Harness(), "ops": _Harness()}
    agent = build_harness_acp_agent(
        live["main"],
        agent_id="main",
        experts=experts,
        resolve_harness=live.__getitem__,
    )
    created = await agent.new_session(cwd=str(tmp_path))
    switched = await agent.set_config_option(
        config_id=ACP_EXPERT_CONFIG_ID,
        session_id=created.session_id,
        value="ops",
    )
    assert isinstance(switched, SetSessionConfigOptionResponse)
    assert switched.config_options[0].current_value == "ops"

    with pytest.raises(RequestError) as excinfo:
        await agent.set_config_option(
            config_id=ACP_EXPERT_CONFIG_ID,
            session_id=created.session_id,
            value="missing",
        )
    assert excinfo.value.code == -32602

    result = await agent.prompt(
        prompt=[{"type": "text", "text": "hi"}],
        session_id=created.session_id,
    )
    assert result.stop_reason == "end_turn"
    assert seen[0] == "ops"
    assert seen[1] == f"acp:{created.session_id}:ops"

    await agent.close_session(session_id=created.session_id)
    reloaded = await agent.load_session(cwd=str(tmp_path), session_id=created.session_id)
    assert reloaded is not None
    assert reloaded.config_options[0].current_value == "ops"


@pytest.mark.asyncio
async def test_set_config_option_rejected_during_active_turn(tmp_path: Path) -> None:
    from acp import RequestError

    from octop_harness.acp.server import ACP_EXPERT_CONFIG_ID

    experts, _unused = _two_experts()
    started = asyncio.Event()
    release = asyncio.Event()

    class _Harness:
        async def stream(self, request: dict[str, Any]) -> Any:
            started.set()
            await release.wait()
            if False:  # pragma: no cover - keep this an async generator
                yield {}

    live = {"main": _Harness(), "ops": _Harness()}
    agent = build_harness_acp_agent(
        live["main"],
        agent_id="main",
        experts=experts,
        resolve_harness=live.__getitem__,
    )
    created = await agent.new_session(cwd=str(tmp_path))
    prompt_task = asyncio.create_task(
        agent.prompt(prompt=[{"type": "text", "text": "hi"}], session_id=created.session_id),
    )
    await started.wait()
    with pytest.raises(RequestError) as excinfo:
        await agent.set_config_option(
            config_id=ACP_EXPERT_CONFIG_ID,
            session_id=created.session_id,
            value="ops",
        )
    assert excinfo.value.code == -32602
    release.set()
    result = await prompt_task
    assert result.stop_reason == "end_turn"


@pytest.mark.asyncio
async def test_single_agent_mode_omits_config_options(tmp_path: Path) -> None:
    agent = build_harness_acp_agent(object(), agent_id="main")
    result = await agent.new_session(cwd=str(tmp_path))
    assert result.config_options is None


@pytest.mark.asyncio
async def test_async_resolve_harness_waits_before_use(tmp_path: Path) -> None:
    experts, _unused = _two_experts()
    ready = asyncio.Event()
    live = {"main": object(), "ops": object()}

    async def resolve(expert_id: str) -> Any:
        await ready.wait()
        return live[expert_id]

    agent = build_harness_acp_agent(
        None,
        agent_id="main",
        experts=experts,
        resolve_harness=resolve,
    )

    async def _release() -> None:
        await asyncio.sleep(0.01)
        ready.set()

    # Creating the session already waits for the expert: it is asked whether it can work in cwd.
    release_task = asyncio.create_task(_release())
    created = await agent.new_session(cwd=str(tmp_path))
    harness = await agent._harness_for_session(created.session_id)
    await release_task
    assert harness is live["main"]


@pytest.mark.asyncio
async def test_v1_missing_cwd_and_system_prompt_are_rejected(tmp_path: Path) -> None:
    from acp import RequestError

    agent = build_harness_acp_agent(object(), agent_id="main")
    missing = tmp_path / "missing"
    with pytest.raises(RequestError) as gone:
        await agent.new_session(cwd=str(missing))
    assert gone.value.code == -32602
    assert gone.value.data["reason"] == "the directory does not exist"

    prompt = {"mode": "append", "content": [{"type": "text", "text": "be brief"}]}
    with pytest.raises(RequestError) as created:
        await agent.new_session(cwd=str(tmp_path), system_prompt=prompt)
    assert created.value.code == -32602
    session = await agent.new_session(cwd=str(tmp_path))
    with pytest.raises(RequestError) as resumed:
        await agent.resume_session(cwd=str(tmp_path), session_id=session.session_id, system_prompt=prompt)
    assert resumed.value.code == -32602
