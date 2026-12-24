"""Preemptible cancel for HarnessAgent.stream."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator
from typing import Any

import pytest

from octop_harness.agent import HarnessAgent
from octop_harness.request import ChatRequest


def _bare_agent() -> HarnessAgent:
    """Minimal HarnessAgent shell for cancel/stream tests (no graph compile)."""

    class _Config:
        def pick_default_model_ref(self) -> str:
            return "test/model"

    agent = object.__new__(HarnessAgent)
    agent._cancel_events = {}
    agent._hitl_resume_configs = {}
    agent._thread_models = {}
    agent._agent_id = None
    agent._config = _Config()  # type: ignore[assignment]
    # stream() pins the runtime so a concurrent close() waits for it.
    agent._lifecycle_lock = threading.Lock()
    agent._in_flight = 0
    agent._close_pending = False
    return agent


@pytest.mark.asyncio
async def test_cancel_preempts_blocked_anext() -> None:
    """cancel() must unblock a stream stuck in await, not wait for the next chunk."""
    started = asyncio.Event()

    async def blocked_stream() -> AsyncIterator[str]:
        yield "first"
        started.set()
        await asyncio.Event().wait()  # blocked forever until aclose/cancel
        yield "should-not-appear"

    agent = _bare_agent()
    cancel_event = asyncio.Event()
    agent._cancel_events["t1"] = cancel_event

    chunks: list[str] = []

    async def consume() -> None:
        async for c in agent._iter_until_cancelled(blocked_stream(), cancel_event):
            chunks.append(c)

    task = asyncio.create_task(consume())
    await asyncio.wait_for(started.wait(), timeout=1.0)
    agent.cancel("t1")
    await asyncio.wait_for(task, timeout=1.0)

    assert chunks == ["first"]


@pytest.mark.asyncio
async def test_iter_completes_normally_without_cancel() -> None:
    async def short_stream() -> AsyncIterator[str]:
        yield "a"
        yield "b"

    agent = _bare_agent()
    event = asyncio.Event()

    chunks = [c async for c in agent._iter_until_cancelled(short_stream(), event)]
    assert chunks == ["a", "b"]


@pytest.mark.asyncio
async def test_stream_cancel_preempts_blocked_protocol() -> None:
    """stream() + cancel(thread_id) must preempt a blocked protocol.stream await."""
    started = asyncio.Event()

    class _Proto:
        async def stream(
            self,
            _messages: Any,
            _config: Any,
            **_kwargs: Any,
        ) -> AsyncIterator[str]:
            yield "first"
            started.set()
            await asyncio.Event().wait()
            yield "should-not-appear"

    agent = _bare_agent()

    def _prepare_call(
        _request: ChatRequest | str | dict[str, Any],
        _protocol: str | None,
    ) -> tuple[Any, Any, _Proto]:
        return [], {}, _Proto()

    agent._prepare_call = _prepare_call  # type: ignore[method-assign]

    chunks: list[str] = []

    async def consume() -> None:
        async for c in agent.stream({"messages": "hi", "thread_id": "t-e2e"}):
            chunks.append(c)

    task = asyncio.create_task(consume())
    await asyncio.wait_for(started.wait(), timeout=1.0)
    agent.cancel("t-e2e")
    await asyncio.wait_for(task, timeout=1.0)

    assert chunks == ["first"]
    assert "t-e2e" not in agent._cancel_events


@pytest.mark.asyncio
async def test_stream_cancel_matches_configurable_thread_id_override() -> None:
    """cancel(override_id) must cancel a stream whose request.thread_id differs from configurable.thread_id."""
    started = asyncio.Event()

    class _Proto:
        async def stream(
            self,
            _messages: Any,
            _config: Any,
            **_kwargs: Any,
        ) -> AsyncIterator[str]:
            yield "first"
            started.set()
            await asyncio.Event().wait()

    agent = _bare_agent()

    def _prepare_call(
        _request: ChatRequest | str | dict[str, Any],
        _protocol: str | None,
    ) -> tuple[Any, Any, _Proto]:
        return [], {"configurable": {"thread_id": "t-override"}}, _Proto()

    agent._prepare_call = _prepare_call  # type: ignore[method-assign]
    agent._start_file_change_window = lambda *_a, **_kw: None  # type: ignore[method-assign]

    chunks: list[str] = []

    async def consume() -> None:
        async for c in agent.stream({"messages": "hi", "thread_id": "t-req"}):
            chunks.append(c)

    task = asyncio.create_task(consume())
    await asyncio.wait_for(started.wait(), timeout=1.0)
    agent.cancel("t-override")
    await asyncio.wait_for(task, timeout=1.0)

    assert chunks == ["first"]
    assert "t-req" not in agent._cancel_events
    assert "t-override" not in agent._cancel_events


@pytest.mark.asyncio
@pytest.mark.filterwarnings("ignore:Direct attribute assignment to ModelRequest.model:DeprecationWarning")
async def test_harness_agent_cancel_kills_e2b_command_and_stops_model(tmp_path: Any) -> None:
    """End-to-end: cancel during execute kills the remote handle and prevents the next model call."""
    from types import SimpleNamespace

    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    from octop_harness.backends.e2b_compat_sandbox import E2BCompatSandbox
    from octop_harness.config import HarnessAgentConfig

    cmd_started = threading.Event()
    cmd_gate = threading.Event()
    cmd_killed = threading.Event()
    model_calls = 0

    class _Handle:
        pid = 9001

        def wait(self) -> SimpleNamespace:
            cmd_started.set()
            cmd_gate.wait(timeout=5.0)
            return SimpleNamespace(stdout="slept-done\n", stderr="", exit_code=0)

        def kill(self) -> bool:
            cmd_killed.set()
            cmd_gate.set()
            return True

    class _Commands:
        def run(self, command: str, *, background: bool = False, timeout: int | None = None) -> Any:
            if "test -d" in command:
                return SimpleNamespace(stdout="", stderr="", exit_code=1)
            if "sleep 45" in command:
                assert background is True
                return _Handle()
            return SimpleNamespace(stdout="", stderr="", exit_code=0)

    class _Files:
        def write(self, path: str, content: bytes | str) -> None:
            pass

        def read(self, path: str, format: str = "bytes") -> bytes:
            raise FileNotFoundError(path)

    fake_sb = SimpleNamespace(
        sandbox_id="sb-e2e-cancel",
        commands=_Commands(),
        files=_Files(),
        kill=lambda: None,
        close=lambda: None,
    )

    class _FakeToolModel(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "fake"

        def bind_tools(self, tools: Any, **kwargs: Any) -> _FakeToolModel:
            return self

        def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
            nonlocal model_calls
            model_calls += 1
            if model_calls == 1:
                msg = AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "execute",
                            "args": {"command": "sleep 45; echo slept-done"},
                            "id": "call_1",
                        }
                    ],
                )
            else:
                msg = AIMessage(content="slept-done")
            return ChatResult(generations=[ChatGeneration(message=msg)])

    backend = E2BCompatSandbox(sandbox=fake_sb)
    cfg = HarnessAgentConfig(
        workspace_dir=tmp_path,
        backend=backend,
        memory_enabled=False,
        bootstrap_enabled=False,
    )
    agent = HarnessAgent(cfg)
    agent._model_factory.get_chat_model = lambda *a, **kw: _FakeToolModel()  # type: ignore[method-assign]
    agent._init_graph()
    try:
        async def _consume() -> list[Any]:
            return [
                chunk
                async for chunk in agent.stream(
                    {"messages": [{"role": "user", "content": "run sleep"}], "thread_id": "thr_cancel_e2e"}
                )
            ]

        task = asyncio.create_task(_consume())
        await asyncio.to_thread(cmd_started.wait, 3.0)
        agent.cancel("thr_cancel_e2e")
        await asyncio.wait_for(task, timeout=3.0)
        assert cmd_killed.is_set(), "remote command handle was not killed on cancel"
        await asyncio.sleep(0.2)
        assert model_calls == 1, f"model ran {model_calls} times after cancel"
        history = await agent.aget_history("thr_cancel_e2e")
        assert all(getattr(m, "content", "") != "slept-done" for m in history)
    finally:
        await agent.aclose()
