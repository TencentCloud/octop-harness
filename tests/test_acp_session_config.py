"""ACP session config options: validation, apply order, load capture, no fallback."""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
from types import SimpleNamespace
from typing import Any

import pytest
from acp.schema import (
    ConfigOptionUpdate,
    InitializeResponse,
    LoadSessionResponse,
    NewSessionResponse,
    ResumeSessionResponse,
    SessionConfigOptionBoolean,
    SessionConfigOptionSelect,
    SetSessionConfigOptionResponse,
)

from octop_harness.acp.client import ACPHostedClient
from octop_harness.acp.mcp_servers import acp_mcp_servers_from_specs
from octop_harness.acp.models import ACPConfig, ACPRunnerConfig
from octop_harness.acp.service import ACPService, _Conversation
from octop_harness.acp.session_config import (
    ACPSessionConfigError,
    apply_session_config_options,
    config_options_from_session,
    desired_config_satisfied,
)
from octop_harness.acp.session_index import resume_or_create_session


def _select(
    config_id: str,
    current: str,
    values: list[str],
    *,
    category: str | None = None,
) -> SessionConfigOptionSelect:
    return SessionConfigOptionSelect.model_validate(
        {
            "id": config_id,
            "name": config_id,
            "category": category,
            "type": "select",
            "currentValue": current,
            "options": [{"value": value, "name": value} for value in values],
        },
    )


def _boolean(config_id: str, current: bool) -> SessionConfigOptionBoolean:
    return SessionConfigOptionBoolean.model_validate(
        {"id": config_id, "name": config_id, "type": "boolean", "currentValue": current},
    )


def _set_response(*options: Any) -> SetSessionConfigOptionResponse:
    return SetSessionConfigOptionResponse.model_validate(
        {"configOptions": [option.model_dump(by_alias=True, exclude_none=True) for option in options]},
    )


def _new_response(session_id: str, *options: Any) -> NewSessionResponse:
    return NewSessionResponse.model_validate(
        {
            "sessionId": session_id,
            "configOptions": [option.model_dump(by_alias=True, exclude_none=True) for option in options],
        },
    )


class _Conn:
    def __init__(self, responses: list[Any] | None = None) -> None:
        self.responses = list(responses or [])
        self.calls: list[tuple[str, str, str | bool]] = []

    async def set_config_option(self, *, config_id: str, session_id: str, value: str | bool) -> Any:
        self.calls.append((config_id, session_id, value))
        result = self.responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


@pytest.mark.asyncio
async def test_empty_config_is_strict_noop() -> None:
    conn = _Conn()
    options = (_select("model", "a", ["a", "b"]),)
    updated = await apply_session_config_options(
        conn,
        session_id="s1",
        desired={},
        initial_options=options,
    )
    assert updated == options
    assert conn.calls == []


@pytest.mark.asyncio
async def test_model_switch_success() -> None:
    conn = _Conn([_set_response(_select("model", "b", ["a", "b"]))])
    updated = await apply_session_config_options(
        conn,
        session_id="s1",
        desired={"model": "b"},
        initial_options=(_select("model", "a", ["a", "b"]),),
    )
    assert conn.calls == [("model", "s1", "b")]
    assert updated[0].current_value == "b"


@pytest.mark.asyncio
async def test_model_then_thinking_uses_updated_directory() -> None:
    initial = (
        _select("model", "a", ["a", "b"]),
        _select("thought_level", "low", ["low", "high"]),
    )
    after_model = (
        _select("model", "b", ["a", "b"]),
        _select("thought_level", "high", ["medium", "high"]),
    )
    after_thinking = (
        _select("model", "b", ["a", "b"]),
        _select("thought_level", "medium", ["medium", "high"]),
    )
    conn = _Conn([_set_response(*after_model), _set_response(*after_thinking)])
    updated = await apply_session_config_options(
        conn,
        session_id="s1",
        # Deliberately insert thinking first; the implementation must reorder.
        desired={"thought_level": "medium", "model": "b"},
        initial_options=initial,
    )
    assert conn.calls == [("model", "s1", "b"), ("thought_level", "s1", "medium")]
    assert updated[1].current_value == "medium"


@pytest.mark.asyncio
async def test_model_not_offered() -> None:
    conn = _Conn()
    with pytest.raises(ACPSessionConfigError, match="not offered"):
        await apply_session_config_options(
            conn,
            session_id="s1",
            desired={"model": "b"},
            initial_options=(_select("thought_level", "high", ["high"]),),
        )
    assert conn.calls == []


@pytest.mark.asyncio
async def test_thinking_not_offered_after_model_update() -> None:
    after_model = (
        _select("model", "b", ["a", "b"]),
        _select("thought_level", "high", ["high"]),
    )
    conn = _Conn([_set_response(*after_model)])
    with pytest.raises(ACPSessionConfigError, match="does not offer 'low'"):
        await apply_session_config_options(
            conn,
            session_id="s1",
            desired={"model": "b", "thought_level": "low"},
            initial_options=(
                _select("model", "a", ["a", "b"]),
                _select("thought_level", "low", ["low", "high"]),
            ),
        )
    assert conn.calls == [("model", "s1", "b")]


@pytest.mark.asyncio
async def test_set_config_option_error_is_explicit() -> None:
    conn = _Conn([RuntimeError("agent rejected")])
    with pytest.raises(ACPSessionConfigError, match="failed") as info:
        await apply_session_config_options(
            conn,
            session_id="s1",
            desired={"model": "b"},
            initial_options=(_select("model", "a", ["a", "b"]),),
            runner="agy",
        )
    assert isinstance(info.value.__cause__, RuntimeError)
    assert info.value.runner == "agy"


@pytest.mark.asyncio
async def test_set_config_option_timeout_is_explicit() -> None:
    class _SlowConn:
        async def set_config_option(self, **_: Any) -> Any:
            await asyncio.sleep(10)
            return None

    with pytest.raises(ACPSessionConfigError, match="timed out"):
        await apply_session_config_options(
            _SlowConn(),
            session_id="s1",
            desired={"model": "b"},
            initial_options=(_select("model", "a", ["a", "b"]),),
            timeout=0.01,
        )


@pytest.mark.asyncio
async def test_current_value_mismatch_is_explicit() -> None:
    conn = _Conn([_set_response(_select("model", "a", ["a", "b"]))])
    with pytest.raises(ACPSessionConfigError, match="currentValue 'a', expected 'b'"):
        await apply_session_config_options(
            conn,
            session_id="s1",
            desired={"model": "b"},
            initial_options=(_select("model", "a", ["a", "b"]),),
        )


@pytest.mark.asyncio
async def test_boolean_option() -> None:
    conn = _Conn([_set_response(_boolean("flag", True))])
    updated = await apply_session_config_options(
        conn,
        session_id="s1",
        desired={"flag": True},
        initial_options=(_boolean("flag", False),),
    )
    assert conn.calls == [("flag", "s1", True)]
    assert updated[0].current_value is True


@pytest.mark.asyncio
async def test_load_response_captures_config_options() -> None:
    class _LoadConn:
        async def load_session(self, cwd: str, session_id: str, **_: Any) -> LoadSessionResponse:
            del cwd
            assert session_id == "sess-old"
            return LoadSessionResponse.model_validate(
                {
                    "configOptions": [
                        _select("model", "a", ["a", "b"]).model_dump(
                            by_alias=True,
                            exclude_none=True,
                        ),
                    ],
                },
            )

        async def new_session(self, cwd: str, **_: Any) -> Any:
            del cwd
            raise AssertionError("load should have been used")

    opened = await resume_or_create_session(
        _LoadConn(),
        cwd="/work",
        session_id="sess-old",
        load_supported=True,
    )
    assert len(opened.config_options) == 1
    assert opened.config_options[0].current_value == "a"


@pytest.mark.asyncio
async def test_load_then_apply_restores_requested_config() -> None:
    class _LoadConn:
        async def load_session(self, cwd: str, session_id: str, **_: Any) -> LoadSessionResponse:
            del cwd
            assert session_id == "sess-old"
            return LoadSessionResponse.model_validate(
                {
                    "configOptions": [
                        _select("model", "a", ["a", "b"]).model_dump(
                            by_alias=True,
                            exclude_none=True,
                        ),
                    ],
                },
            )

        async def new_session(self, cwd: str, **_: Any) -> Any:
            del cwd
            raise AssertionError("load should have been used")

    opened = await resume_or_create_session(
        _LoadConn(),
        cwd="/work",
        session_id="sess-old",
        load_supported=True,
    )
    conn = _Conn([_set_response(_select("model", "b", ["a", "b"]))])
    updated = await apply_session_config_options(
        conn,
        session_id=opened.session_id,
        desired={"model": "b"},
        initial_options=opened.config_options,
    )
    assert conn.calls == [("model", "sess-old", "b")]
    assert updated[0].current_value == "b"


@pytest.mark.asyncio
async def test_no_config_options_without_desired_keeps_working() -> None:
    class _NewConn:
        async def new_session(self, cwd: str, **_: Any) -> NewSessionResponse:
            del cwd
            return NewSessionResponse.model_validate({"sessionId": "sess-new"})

    opened = await resume_or_create_session(
        _NewConn(),
        cwd="/work",
        session_id=None,
        load_supported=False,
    )
    assert opened.config_options == ()
    assert (
        await apply_session_config_options(
            _Conn(),
            session_id=opened.session_id,
            desired={},
            initial_options=opened.config_options,
        )
        == ()
    )


@pytest.mark.asyncio
async def test_reload_mcp_captures_loaded_config_options() -> None:
    servers = acp_mcp_servers_from_specs(
        {"notes": {"transport": "http", "url": "http://127.0.0.1/mcp"}},
    )

    class _LoadConn:
        async def load_session(self, **_: Any) -> LoadSessionResponse:
            return LoadSessionResponse.model_validate(
                {
                    "configOptions": [
                        _select("model", "a", ["a", "b"]).model_dump(
                            by_alias=True,
                            exclude_none=True,
                        ),
                    ],
                },
            )

    class _Client:
        def __init__(self) -> None:
            self.config_options: tuple[Any, ...] = ()

        def set_config_options(self, options: Any) -> None:
            self.config_options = tuple(options)

    client = _Client()
    conversation = _Conversation(
        thread_id="t1",
        runner="agy",
        acp_session_id="sess-1",
        cwd="/work",
        conn=_LoadConn(),
        process=SimpleNamespace(pid=999999, returncode=None),
        client=client,  # type: ignore[arg-type]
        exit_stack=AsyncExitStack(),
        turn_lock=asyncio.Lock(),
        load_supported=True,
        mcp_key="previous",
    )
    restart = await ACPService(config=ACPConfig())._reload_mcp(conversation, servers)
    assert restart is False
    assert conversation.config_options[0].current_value == "a"
    assert client.config_options[0].current_value == "a"


def test_config_option_update_is_stored() -> None:
    client = ACPHostedClient(
        runner_name="agy",
        runner_config=ACPRunnerConfig(enabled=True, command="agy"),
        cwd="/work",
    )
    update = ConfigOptionUpdate.model_validate(
        {
            "sessionUpdate": "config_option_update",
            "configOptions": [
                _select("model", "b", ["a", "b"]).model_dump(by_alias=True, exclude_none=True),
            ],
        },
    )
    asyncio.run(client.session_update("s1", update))
    assert len(client.config_options) == 1
    assert client.config_options[0].current_value == "b"


def test_resume_response_options_are_captured() -> None:
    response = ResumeSessionResponse.model_validate(
        {
            "configOptions": [
                _select("model", "a", ["a", "b"]).model_dump(by_alias=True, exclude_none=True),
            ],
        },
    )
    captured = config_options_from_session(response)
    assert len(captured) == 1
    assert captured[0].current_value == "a"


def test_runner_config_roundtrip_keeps_optional_field() -> None:
    raw = {
        "enabled": True,
        "command": "agy",
        "args": ["acp"],
        "session_config_options": {"model": "model-x", "thought_level": "medium"},
    }
    runner = ACPRunnerConfig.from_dict(raw)
    assert runner.session_config_options == raw["session_config_options"]
    assert runner.to_dict()["session_config_options"] == raw["session_config_options"]
    assert "session_config_options" not in ACPRunnerConfig(enabled=True, command="agy").to_dict()


def test_runner_config_rejects_non_string_bool_value() -> None:
    with pytest.raises(ValueError, match="string or boolean"):
        ACPRunnerConfig.from_dict(
            {"enabled": True, "command": "agy", "session_config_options": {"model": 1}},
        )


def test_desired_config_satisfied_compares_current_values() -> None:
    options = (_select("model", "a", ["a", "b"]),)
    assert desired_config_satisfied(options, {"model": "a"}) is True
    assert desired_config_satisfied(options, {"model": "b"}) is False
    assert desired_config_satisfied((), {}) is True


def test_desired_config_rejects_mode() -> None:
    with pytest.raises(ACPSessionConfigError, match="must not contain 'mode'"):
        desired_config_satisfied((), {"mode": "plan"})


class _PromptConn:
    def __init__(self, *, options: tuple[Any, ...], responses: list[Any] | None = None) -> None:
        self.options = options
        self.responses = list(responses or [])
        self.events: list[tuple[str, ...]] = []

    async def set_config_option(self, *, config_id: str, session_id: str, value: str | bool) -> Any:
        assert session_id == "sess-1"
        self.events.append(("config", config_id, str(value)))
        result = self.responses.pop(0)
        if isinstance(result, Exception):
            raise result
        self.options = config_options_from_session(result)
        return result

    async def prompt(self, *, session_id: str, prompt: list[Any]) -> Any:
        assert session_id == "sess-1"
        assert prompt
        self.events.append(("prompt",))
        return SimpleNamespace(stop_reason="end_turn")

    async def set_session_mode(self, *, session_id: str, mode_id: str) -> Any:
        self.events.append(("mode", session_id, mode_id))
        return SimpleNamespace()

    async def close_session(self, *, session_id: str) -> Any:
        self.events.append(("close", session_id))
        return SimpleNamespace()


def _conversation(
    conn: _PromptConn,
    runner: str,
    *,
    runner_config: ACPRunnerConfig,
) -> _Conversation:
    client = ACPHostedClient(runner_name=runner, runner_config=runner_config, cwd="/work")
    client.set_config_options(conn.options)
    return _Conversation(
        thread_id="t1",
        runner=runner,
        acp_session_id="sess-1",
        cwd="/work",
        conn=conn,
        process=SimpleNamespace(pid=999999, returncode=None),
        client=client,
        exit_stack=AsyncExitStack(),
        turn_lock=asyncio.Lock(),
        config_options=conn.options,
    )


async def _run(
    service: ACPService,
    conversation: _Conversation,
    *,
    runner: str,
    messages: list[dict[str, Any]] | None = None,
    session_mode: str = "",
) -> dict[str, Any]:
    async def _get_or_create_session(**_: Any) -> _Conversation:
        return conversation

    service._get_or_create_session = _get_or_create_session  # type: ignore[method-assign]
    service._sessions[("t1", runner)] = conversation

    async def _on_message(_payload: dict[str, Any], _is_last: bool) -> None:
        return None

    return await service.run_turn(
        thread_id="t1",
        runner=runner,
        prompt_blocks=[{"type": "text", "text": "hello"}],
        cwd="/work",
        on_message=_on_message,
        mcp_servers=messages,
        session_mode=session_mode,
    )


@pytest.mark.asyncio
async def test_configured_runner_advertises_config_capability(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    import acp

    captured: dict[str, Any] = {}

    class _Conn:
        async def initialize(self, **kwargs: Any) -> InitializeResponse:
            captured.update(kwargs)
            return InitializeResponse.model_validate(
                {"protocolVersion": 1, "agentCapabilities": {"loadSession": False}},
            )

        async def new_session(self, **_: Any) -> NewSessionResponse:
            return NewSessionResponse.model_validate({"sessionId": "sess-1"})

        async def close_session(self, **_: Any) -> None:
            return None

    class _Ctx:
        async def __aenter__(self) -> tuple[_Conn, Any]:
            return _Conn(), SimpleNamespace(pid=0, returncode=None)

        async def __aexit__(self, *_: Any) -> None:
            return None

    monkeypatch.setattr(acp, "spawn_agent_process", lambda *_a, **_k: _Ctx())
    runner_config = ACPRunnerConfig(
        enabled=True,
        command="fake",
        session_config_options={"model": "a"},
    )
    service = ACPService(config=ACPConfig(runners={"agy": runner_config}))
    await service._open_conversation(
        thread_id="t1",
        runner="agy",
        cwd=str(tmp_path),
        runner_config=runner_config,
    )
    capabilities = captured["capabilities"]
    if "session" not in getattr(type(capabilities), "model_fields", {}):
        pytest.skip("agent-client-protocol < 0.11 has no session.configOptions capability field")
    assert capabilities.session is not None
    assert capabilities.session.config_options is not None


@pytest.mark.asyncio
async def test_unconfigured_runner_keeps_initialize_capabilities_unchanged(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    import acp

    captured: dict[str, Any] = {}

    class _Conn:
        async def initialize(self, **kwargs: Any) -> InitializeResponse:
            captured.update(kwargs)
            return InitializeResponse.model_validate(
                {"protocolVersion": 1, "agentCapabilities": {"loadSession": False}},
            )

        async def new_session(self, **_: Any) -> NewSessionResponse:
            return NewSessionResponse.model_validate({"sessionId": "sess-1"})

        async def close_session(self, **_: Any) -> None:
            return None

    class _Ctx:
        async def __aenter__(self) -> tuple[_Conn, Any]:
            return _Conn(), SimpleNamespace(pid=0, returncode=None)

        async def __aexit__(self, *_: Any) -> None:
            return None

    monkeypatch.setattr(acp, "spawn_agent_process", lambda *_a, **_k: _Ctx())
    runner_config = ACPRunnerConfig(enabled=True, command="fake")
    service = ACPService(config=ACPConfig(runners={"agy": runner_config}))
    await service._open_conversation(
        thread_id="t1",
        runner="agy",
        cwd=str(tmp_path),
        runner_config=runner_config,
    )
    capabilities = captured["capabilities"]
    if hasattr(capabilities, "session"):
        assert capabilities.session is None


@pytest.mark.asyncio
async def test_close_tolerates_sdk_queue_closed_race() -> None:
    class _ExitStack:
        async def aclose(self) -> None:
            raise RuntimeError("mssage queue already closed")

    conversation = _Conversation(
        thread_id="t1",
        runner="agy",
        acp_session_id="sess-1",
        cwd="/work",
        conn=_PromptConn(options=()),
        process=SimpleNamespace(pid=999999, returncode=None),
        client=SimpleNamespace(),  # unused by close path
        exit_stack=_ExitStack(),  # type: ignore[arg-type]
        turn_lock=asyncio.Lock(),
    )
    await ACPService(config=ACPConfig())._close_conversation(conversation)


@pytest.mark.asyncio
async def test_run_turn_applies_config_before_prompt() -> None:
    runner_config = ACPRunnerConfig(
        enabled=True,
        command="agy",
        session_config_options={"model": "b"},
    )
    conn = _PromptConn(
        options=(_select("model", "a", ["a", "b"]),),
        responses=[_set_response(_select("model", "b", ["a", "b"]))],
    )
    service = ACPService(config=ACPConfig(runners={"agy": runner_config}))
    result = await _run(service, _conversation(conn, "agy", runner_config=runner_config), runner="agy")
    assert result["status"] == "completed"
    assert conn.events[0][0] == "config"
    assert conn.events[-1] == ("prompt",)


@pytest.mark.asyncio
async def test_apply_uses_latest_client_config_options() -> None:
    runner_config = ACPRunnerConfig(
        enabled=True,
        command="agy",
        session_config_options={"model": "b"},
    )
    conn = _PromptConn(options=())
    conversation = _conversation(conn, "agy", runner_config=runner_config)
    conversation.config_options = (_select("model", "a", ["a", "b"]),)
    conversation.client.set_config_options((_select("model", "b", ["a", "b"]),))
    service = ACPService(config=ACPConfig(runners={"agy": runner_config}))
    await service._apply_session_config_options(conversation, {"model": "b"})
    assert conn.events == []


@pytest.mark.asyncio
async def test_run_turn_reuse_with_satisfied_config_skips_setter() -> None:
    runner_config = ACPRunnerConfig(
        enabled=True,
        command="agy",
        session_config_options={"model": "b"},
    )
    conn = _PromptConn(options=(_select("model", "b", ["a", "b"]),))
    conversation = _conversation(conn, "agy", runner_config=runner_config)
    service = ACPService(config=ACPConfig(runners={"agy": runner_config}))
    await _run(service, conversation, runner="agy")
    assert conn.events == [("prompt",)]


@pytest.mark.asyncio
async def test_run_turn_reapplies_config_after_mode_switch() -> None:
    runner_config = ACPRunnerConfig(
        enabled=True,
        command="agy",
        session_config_options={"model": "b"},
    )
    conn = _PromptConn(
        options=(_select("model", "a", ["a", "b"]),),
        responses=[
            _set_response(_select("model", "b", ["a", "b"])),
            _set_response(_select("model", "b", ["a", "b"])),
        ],
    )
    conversation = _conversation(conn, "agy", runner_config=runner_config)
    conversation.available_modes = (SimpleNamespace(mode_id="plan"),)
    conversation.current_mode_id = "default"
    conversation.default_mode_id = "plan"
    service = ACPService(config=ACPConfig(runners={"agy": runner_config}))
    await _run(service, conversation, runner="agy", session_mode="plan")
    assert conn.events == [
        ("config", "model", "b"),
        ("mode", "sess-1", "plan"),
        ("config", "model", "b"),
        ("prompt",),
    ]


@pytest.mark.asyncio
async def test_run_turn_without_config_does_not_call_setter() -> None:
    runner_config = ACPRunnerConfig(enabled=True, command="agy")
    conn = _PromptConn(options=(_select("model", "a", ["a", "b"]),))
    service = ACPService(config=ACPConfig(runners={"agy": runner_config}))
    await _run(service, _conversation(conn, "agy", runner_config=runner_config), runner="agy")
    assert conn.events == [("prompt",)]


@pytest.mark.asyncio
async def test_run_turn_unsupported_config_errors_before_prompt() -> None:
    runner_config = ACPRunnerConfig(
        enabled=True,
        command="agy",
        session_config_options={"model": "b"},
    )
    conn = _PromptConn(options=())
    service = ACPService(config=ACPConfig(runners={"agy": runner_config}))
    with pytest.raises(ACPSessionConfigError, match="did not expose configOptions"):
        await _run(service, _conversation(conn, "agy", runner_config=runner_config), runner="agy")
    assert conn.events == [("close", "sess-1")]
    assert await service.get_session("t1", "agy") is None


@pytest.mark.asyncio
async def test_codex_shaped_runner_without_config_is_unchanged() -> None:
    runner_config = ACPRunnerConfig(enabled=True, command="npx", args=["-y", "codex-acp"])
    conn = _PromptConn(options=())
    service = ACPService(config=ACPConfig(runners={"codex": runner_config}))
    result = await _run(service, _conversation(conn, "codex", runner_config=runner_config), runner="codex")
    assert result["status"] == "completed"
    assert conn.events == [("prompt",)]
