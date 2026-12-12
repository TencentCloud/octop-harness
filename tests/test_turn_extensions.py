"""Turn extension snapshots in tools and per-execution child environments."""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import subprocess
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TypedDict
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt.tool_node import ToolNode

_ENV = "OCTOP_EXTENSIONS_JSON"
_MISSING = object()


class _State(TypedDict):
    done: bool


class _ExecutionState(TypedDict):
    command: str


@pytest.fixture(params=["local", "bwrap", "docker"])
def execution_backend(
    request: pytest.FixtureRequest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[str, Any, Any]]:
    """Build each execution backend with an SDK/process boundary that tests can patch."""
    kind = request.param
    monkeypatch.setenv(_ENV, "process-stale")
    if kind == "docker":
        from octop_harness.backends.docker_sandbox import DockerSandbox

        container = MagicMock()
        container.id = "turn-extensions"
        container.status = "running"
        container.exec_run.return_value = (0, b"ok\n")
        docker_mod = MagicMock()
        docker_mod.errors.NotFound = type("NotFound", (Exception,), {})
        docker_mod.errors.ImageNotFound = type("ImageNotFound", (Exception,), {})
        docker_mod.errors.APIError = type("APIError", (Exception,), {})
        client = MagicMock()
        client.containers.run.return_value = container
        client.containers.get.side_effect = docker_mod.errors.NotFound("missing")
        client.images.get.return_value = MagicMock()
        client.api.exec_create.return_value = {"Id": "exec-default"}
        client.api.exec_start.return_value = b"ok\n"
        client.api.exec_inspect.return_value = {"ExitCode": 0, "Pid": 1, "Running": False}
        with patch.dict(sys.modules, {"docker": docker_mod}):
            backend = DockerSandbox(workspace_dir=tmp_path, environment={_ENV: "docker-static"}, client=client)
            yield kind, backend, client
            backend.close()
        return

    from octop_harness.backends.bwrap_shell import BubbledLocalShellBackend
    from octop_harness.backends.local_shell import HarnessLocalShellBackend

    backend_type = BubbledLocalShellBackend if kind == "bwrap" else HarnessLocalShellBackend
    kwargs = {"bwrap_path": "/mock/bwrap"} if kind == "bwrap" else {}
    backend = backend_type(
        root_dir=tmp_path,
        workspace_dir=tmp_path,
        virtual_mode=True,
        inherit_env=True,
        env={_ENV: f"{kind}-static"},
        **kwargs,
    )
    yield kind, backend, None


@contextmanager
def _capture_spawns(
    kind: str,
    client: Any,
    *,
    barrier: threading.Barrier | None = None,
) -> Iterator[dict[str, dict[str, str]]]:
    """Capture spawn environments, optionally pausing after refresh and before injection."""
    environments: dict[str, dict[str, str]] = {}
    from octop_harness.turn_extensions import resolve_turn_extensions_env

    def record(command: str, env: dict[str, str]) -> None:
        environments[command] = env

    def resolve_env(base_env: dict[str, str]) -> dict[str, str]:
        if barrier is not None:
            barrier.wait(timeout=10)
        return resolve_turn_extensions_env(base_env)

    if kind == "docker":

        def exec_create(_container_id: str, cmd: list[str], **kwargs: Any) -> dict[str, str]:
            command = cmd[-1]
            record(command, kwargs["environment"])
            return {"Id": command}

        with (
            patch(
                "octop_harness.backends.docker_sandbox.resolve_turn_extensions_env",
                side_effect=resolve_env,
            ),
            patch.object(client.api, "exec_create", side_effect=exec_create),
        ):
            yield environments
        return

    def fake_run(command: str | list[str], **_kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        marker = command if isinstance(command, str) else command[-1]
        record(marker, _kwargs["env"])
        return subprocess.CompletedProcess(command, 0, stdout=b"ok\n", stderr=b"")

    module = "bwrap_shell" if kind == "bwrap" else "local_shell"
    with (
        patch(
            f"octop_harness.backends.{module}.resolve_turn_extensions_env",
            side_effect=resolve_env,
        ),
        patch(f"octop_harness.backends.{module}.subprocess.run", side_effect=fake_run),
    ):
        yield environments


def _execution_graph(backend: Any) -> Any:
    async def execute(state: _ExecutionState) -> dict[str, str]:
        response = await backend.aexecute(state["command"])
        assert response.exit_code == 0
        return {"command": state["command"]}

    builder = StateGraph(_ExecutionState)
    builder.add_node("execute", execute)
    builder.add_edge(START, "execute")
    builder.add_edge("execute", END)
    return builder.compile()


def _config(value: object = _MISSING) -> dict[str, Any]:
    configurable = {} if value is _MISSING else {"octop_extensions": value}
    return {"configurable": configurable}


@pytest.mark.parametrize(
    "value",
    [
        None,
        {},
        True,
        False,
        0,
        1.25,
        "文本",
        ["nested", {"ok": True}],
        {"nested": {"文本": "值", "items": [1, False, None]}},
    ],
)
def test_current_extensions_restores_arbitrary_json(value: object) -> None:
    from octop_harness import current_extensions

    seen: list[object] = []

    def observe(_state: _State) -> dict[str, bool]:
        seen.append(current_extensions())
        return {"done": True}

    builder = StateGraph(_State)
    builder.add_node("observe", observe)
    builder.add_edge(START, "observe")
    builder.add_edge("observe", END)
    builder.compile().invoke({"done": False}, config=_config(value))
    assert seen == [value]


def test_current_extensions_distinguishes_missing_only_for_env_and_returns_deepcopy() -> None:
    from octop_harness import OCTOP_EXTENSIONS_CONFIG_KEY, OCTOP_EXTENSIONS_ENV, current_extensions
    from octop_harness.turn_extensions import resolve_turn_extensions_env

    assert OCTOP_EXTENSIONS_CONFIG_KEY == "octop_extensions"
    assert OCTOP_EXTENSIONS_ENV == _ENV
    original = {"nested": {"items": [1]}}
    seen: list[tuple[object, dict[str, str], dict[str, str]]] = []

    def observe(_state: _State) -> dict[str, bool]:
        first = current_extensions()
        if first is not None:
            assert isinstance(first, dict)
            first["nested"]["items"].append(2)
        seen.append(
            (
                current_extensions(),
                resolve_turn_extensions_env({_ENV: "stale"}),
                resolve_turn_extensions_env({}),
            )
        )
        return {"done": True}

    builder = StateGraph(_State)
    builder.add_node("observe", observe)
    builder.add_edge(START, "observe")
    builder.add_edge("observe", END)
    graph = builder.compile()
    graph.invoke({"done": False}, config=_config(original))
    graph.invoke({"done": False}, config=_config())
    graph.invoke({"done": False}, config=_config(None))

    assert seen[0][0] == original == {"nested": {"items": [1]}}
    assert seen[0][1][_ENV] == '{"nested":{"items":[1]}}'
    assert seen[0][2] == {_ENV: '{"nested":{"items":[1]}}'}
    assert seen[1][0] is None
    assert _ENV not in seen[1][1]
    assert seen[2][0] is None
    assert seen[2][1][_ENV] == "null"


def test_turn_extensions_env_rejects_non_json_nan() -> None:
    from octop_harness.turn_extensions import resolve_turn_extensions_env

    errors: list[str] = []

    def observe(_state: _State) -> dict[str, bool]:
        with pytest.raises(ValueError):
            resolve_turn_extensions_env({})
        errors.append("raised")
        return {"done": True}

    builder = StateGraph(_State)
    builder.add_node("observe", observe)
    builder.add_edge(START, "observe")
    builder.add_edge("observe", END)
    builder.compile().invoke({"done": False}, config=_config(float("nan")))
    assert errors == ["raised"]


def test_host_execute_distinguishes_none_from_explicitly_empty_env(tmp_path: Path) -> None:
    from octop_harness.backends.local_shell import HarnessLocalShellBackend

    backend = HarnessLocalShellBackend(
        root_dir=tmp_path,
        workspace_dir=tmp_path,
        inherit_env=False,
        env={"STATIC": "backend"},
    )
    backend._refresh_execute_env()
    snapshot = {"turn": "local"}
    environments: dict[str, dict[str, str]] = {}

    def fake_run(command: str, **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        environments[command] = kwargs["env"]
        return subprocess.CompletedProcess(command, 0, stdout=b"ok\n", stderr=b"")

    with (
        patch(
            "octop_harness.middleware.runtime.current_configurable",
            return_value={"octop_extensions": snapshot},
        ),
        patch("octop_harness.backends.local_shell.subprocess.run", side_effect=fake_run),
    ):
        default_env = backend._execute_on_host("default-env", timeout=1)
        empty_env = backend._execute_on_host("empty-env", timeout=1, env={})

    assert default_env.exit_code == empty_env.exit_code == 0
    assert environments["default-env"]["STATIC"] == "backend"
    assert "STATIC" not in environments["empty-env"]
    assert json.loads(environments["default-env"][_ENV]) == snapshot
    assert json.loads(environments["empty-env"][_ENV]) == snapshot


@pytest.mark.asyncio
async def test_execute_injects_compact_unicode_and_clears_missing_values(
    execution_backend: tuple[str, Any, Any],
) -> None:
    kind, backend, client = execution_backend
    graph = _execution_graph(backend)
    snapshot = {"nested": {"文本": "值"}, "items": [1, True, None]}
    with _capture_spawns(kind, client) as environments:
        await graph.ainvoke({"command": "with-data"}, config=_config(snapshot))
        await graph.ainvoke({"command": "without-data"}, config=_config())
        await graph.ainvoke({"command": "explicit-null"}, config=_config(None))

    expected = json.dumps(snapshot, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    assert environments["with-data"][_ENV] == expected
    assert "文本" in environments["with-data"][_ENV]
    assert _ENV not in environments["without-data"]
    assert environments["explicit-null"][_ENV] == "null"
    assert len({id(environments[name]) for name in ("with-data", "without-data", "explicit-null")}) == 3
    assert os.environ[_ENV] == "process-stale"
    if kind == "docker":
        assert backend._environment[_ENV] == "docker-static"
    else:
        assert backend._env[_ENV] == f"{kind}-static"
        assert backend._extra_env[_ENV] == f"{kind}-static"
        assert environments["with-data"] is not backend._env


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["missing-binary", "already-disabled"])
async def test_bwrap_host_fallback_preserves_turn_extensions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    from octop_harness.backends.bwrap_shell import BubbledLocalShellBackend

    monkeypatch.setenv(_ENV, "process-stale")
    backend = BubbledLocalShellBackend(
        root_dir=tmp_path,
        workspace_dir=tmp_path,
        bwrap_path="/mock/bwrap",
        inherit_env=False,
        env={_ENV: "bwrap-static"},
    )
    if failure == "already-disabled":
        backend._bwrap_path = None
    graph = _execution_graph(backend)
    snapshot = {"fallback": failure, "nested": ["值", None]}
    environments: dict[str, dict[str, str]] = {}

    def fake_run(command: str | list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        if failure == "missing-binary" and isinstance(command, list):
            raise FileNotFoundError("bwrap")
        marker = command if isinstance(command, str) else command[-1]
        environments[marker] = kwargs["env"]
        return subprocess.CompletedProcess(command, 0, stdout=b"ok\n", stderr=b"")

    with patch("octop_harness.backends.bwrap_shell.subprocess.run", side_effect=fake_run):
        await graph.ainvoke({"command": "host-fallback"}, config=_config(snapshot))

    assert backend._bwrap_path is None
    assert json.loads(environments["host-fallback"][_ENV]) == snapshot
    assert environments["host-fallback"] is not backend._env
    assert os.environ[_ENV] == "process-stale"
    assert backend._extra_env[_ENV] == "bwrap-static"
    assert backend._env[_ENV] == "bwrap-static"


@pytest.mark.asyncio
async def test_forced_concurrent_execute_calls_do_not_cross_turns(
    execution_backend: tuple[str, Any, Any],
) -> None:
    kind, backend, client = execution_backend
    graph = _execution_graph(backend)
    barrier = threading.Barrier(2)
    first = {"turn": "A", "nested": {"text": "甲"}}
    second = ["乙", {"turn": "B"}]
    with _capture_spawns(kind, client, barrier=barrier) as environments:
        await asyncio.gather(
            graph.ainvoke({"command": "turn-A"}, config=_config(first)),
            graph.ainvoke({"command": "turn-B"}, config=_config(second)),
        )

    assert json.loads(environments["turn-A"][_ENV]) == first
    assert json.loads(environments["turn-B"][_ENV]) == second
    assert environments["turn-A"] is not environments["turn-B"]


@pytest.mark.asyncio
async def test_deepagents_execute_tool_propagates_context_to_sync_execute_thread(tmp_path: Path) -> None:
    """Exercise DeepAgents' real execute tool, including its aexecute/to_thread hop."""
    from deepagents.middleware.filesystem import FilesystemMiddleware

    from octop_harness.backends.local_shell import HarnessLocalShellBackend

    backend = HarnessLocalShellBackend(
        root_dir=tmp_path,
        workspace_dir=tmp_path,
        virtual_mode=True,
        inherit_env=False,
        env={_ENV: "stale"},
    )
    middleware = FilesystemMiddleware(
        backend=backend,
        tools=["read_file", "execute"],
        tool_token_limit_before_evict=None,
    )
    node = ToolNode(middleware.tools)
    builder = StateGraph(MessagesState)
    builder.add_node("tools", node)
    builder.add_edge(START, "tools")
    builder.add_edge("tools", END)
    graph = builder.compile()
    snapshot = {"source": "真实工具链", "nested": [1, {"ok": True}]}
    environments: dict[str, dict[str, str]] = {}
    thread_ids: dict[str, int] = {}

    def fake_run(command: str, **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        environments[command] = kwargs["env"]
        thread_ids[command] = threading.get_ident()
        return subprocess.CompletedProcess(command, 0, stdout=b"ok\n", stderr=b"")

    message = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "execute",
                "args": {"command": "skill-script"},
                "id": "execute-1",
                "type": "tool_call",
            }
        ],
    )
    with patch("octop_harness.backends.local_shell.subprocess.run", side_effect=fake_run):
        await graph.ainvoke({"messages": [message]}, config=_config(snapshot))

    assert json.loads(environments["skill-script"][_ENV]) == snapshot
    assert thread_ids["skill-script"] != threading.get_ident()
    assert backend._env[_ENV] == "stale"


def test_real_local_subprocess_reads_turn_extensions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run a real child process and assert the JSON returned by ``execute``."""
    from octop_harness.backends.local_shell import HarnessLocalShellBackend

    monkeypatch.setenv(_ENV, "process-stale")
    script = 'import os,sys; sys.stdout.buffer.write(os.environ["OCTOP_EXTENSIONS_JSON"].encode("utf-8"))'
    argv = [sys.executable, "-c", script]
    command = subprocess.list2cmdline(argv) if os.name == "nt" else shlex.join(argv)
    backend = HarnessLocalShellBackend(
        root_dir=tmp_path,
        workspace_dir=tmp_path,
        virtual_mode=True,
        inherit_env=True,
        env={_ENV: "backend-stale"},
    )
    snapshot = {"文本": {"nested": [1, None, True]}, "empty": {}}
    outputs: list[str] = []

    def execute(state: _ExecutionState) -> dict[str, str]:
        response = backend.execute(state["command"])
        assert response.exit_code == 0, response.output
        outputs.append(response.output)
        return {"command": state["command"]}

    builder = StateGraph(_ExecutionState)
    builder.add_node("execute", execute)
    builder.add_edge(START, "execute")
    builder.add_edge("execute", END)
    graph = builder.compile()
    graph.invoke({"command": command}, config=_config(snapshot))

    expected = json.dumps(snapshot, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    assert outputs == [expected]
    assert json.loads(outputs[0]) == snapshot
    assert os.environ[_ENV] == "process-stale"
    assert backend._env[_ENV] == "backend-stale"
