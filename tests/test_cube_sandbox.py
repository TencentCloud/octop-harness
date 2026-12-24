"""Exercise CubeSandbox through the public backend resolver with mock SDKs."""

from __future__ import annotations

import base64
import dataclasses
import json
import multiprocessing
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Barrier, Lock
from types import SimpleNamespace
from typing import Any, NamedTuple
from unittest.mock import Mock, call

import pytest
from deepagents.backends.protocol import FILE_NOT_FOUND, INVALID_PATH, IS_DIRECTORY, PERMISSION_DENIED

from octop_harness.backends import CubeSandbox, resolve_backend, spec_supports_execution
from octop_harness.backends import cube_sandbox as backend


class MockCommandExitError(Exception):
    stdout = "partial"
    stderr = "failed"
    exit_code = 7


class MockTimeoutError(Exception):
    pass


class MockNotFoundError(Exception):
    pass


@pytest.fixture
def sandbox() -> Mock:
    mock = Mock(sandbox_id="cube-test")
    mock.commands.run.return_value = SimpleNamespace(stdout="", stderr="", exit_code=0)
    mock.files.read.return_value = bytearray(b"\x89\x00")
    return mock


def test_resolve_and_run(sandbox: Mock) -> None:
    spec = {"type": "cubesandbox", "sandbox": sandbox, "command_timeout": 45}
    remote = resolve_backend(spec)
    assert isinstance(remote, CubeSandbox)
    assert remote.sandbox_fs and remote.virtual_mode and spec_supports_execution(spec)
    sandbox.commands.run.return_value = SimpleNamespace(stdout="out\n", stderr="err\n", exit_code=3)
    response = remote.execute("test command")
    assert (response.output, response.exit_code) == ("out\nerr", 3)
    assert sandbox.commands.run.call_args_list[0] == call("mkdir -p -- /workspace", timeout=45)
    assert sandbox.commands.run.call_args_list[-1] == call("cd -- /workspace || exit $?\ntest command", timeout=45)


def test_binary_io_and_path_errors(sandbox: Mock) -> None:
    remote = CubeSandbox(sandbox=sandbox)
    assert [r.error for r in remote.upload_files([("/a/b.png", b"\x89\x00"), ("../escape", b"x")])] == [
        None,
        INVALID_PATH,
    ]
    sandbox.files.write.assert_called_once_with("/workspace/a/b.png", b"\x89\x00")
    response = remote.download_files(["/a/b.png", "/a/../etc", "//a", "/a\x00z"])
    assert response[0].content == b"\x89\x00"
    assert [r.error for r in response] == [None, INVALID_PATH, INVALID_PATH, INVALID_PATH]
    sandbox.files.read.assert_called_once_with("/workspace/a/b.png", format="bytes")


def test_uploads_land_in_the_guest_workspace(sandbox: Mock) -> None:
    remote = CubeSandbox(sandbox=sandbox)
    uploaded = remote.upload_files([("/inbound/note.txt", b"hi"), ("/workspace/keep.txt", b"ok")])
    assert [item.error for item in uploaded] == [None, None]
    assert sandbox.files.write.call_args_list == [
        call("/workspace/inbound/note.txt", b"hi"),
        call("/workspace/keep.txt", b"ok"),
    ]
    assert remote.download_files(["/inbound/note.txt"])[0].content == b"\x89\x00"
    sandbox.files.read.assert_called_with("/workspace/inbound/note.txt", format="bytes")


def test_file_errors_and_quoted_mutations(sandbox: Mock) -> None:
    remote = CubeSandbox(sandbox=sandbox)
    sandbox.files.read.side_effect = [IsADirectoryError(), FileNotFoundError(), PermissionError()]
    sandbox.commands.run.return_value = SimpleNamespace(stdout="", stderr="", exit_code=1)
    assert [r.error for r in remote.download_files(["/dir", "/missing", "/denied"])] == [
        IS_DIRECTORY,
        FILE_NOT_FOUND,
        PERMISSION_DENIED,
    ]
    sandbox.commands.run.return_value.exit_code = 0
    remote.mkdir_path("/a b")
    remote.move_path("/a b/x", "/new dir/y")
    remote.delete_path("/new dir")
    assert sandbox.commands.run.call_args_list[-3:] == [
        call("cd -- /workspace || exit $?\nmkdir -p -- '/workspace/a b'", timeout=120),
        call(
            "cd -- /workspace || exit $?\n"
            "mkdir -p -- '/workspace/new dir' && mv -- '/workspace/a b/x' '/workspace/new dir/y'",
            timeout=120,
        ),
        call("cd -- /workspace || exit $?\nrm -rf -- '/workspace/new dir'", timeout=120),
    ]
    with pytest.raises(ValueError, match=r"workspace root"):
        remote.delete_path("/")


def test_native_missing_optional_file(sandbox: Mock) -> None:
    remote = CubeSandbox(sandbox=sandbox)
    sandbox.files.read.side_effect = RuntimeError(
        "Failed to read /workspace/SOUL.md: path '/workspace/SOUL.md' does not exist"
    )
    sandbox.commands.run.return_value = SimpleNamespace(stdout="", stderr="", exit_code=1)
    assert remote.download_files(["/SOUL.md"])[0].error == FILE_NOT_FOUND


def test_native_is_preferred_and_e2b_is_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    mocked = Mock(__name__="e2b")
    calls = []

    def load(name: str) -> Mock:
        calls.append(name)
        if name == "cubesandbox":
            raise ModuleNotFoundError(name=name)
        return mocked

    monkeypatch.setattr(backend.importlib, "import_module", load)
    assert backend._load_sdk(None) is mocked
    assert calls == ["cubesandbox", "e2b"]


def test_e2b_command_exit_and_timeout(monkeypatch: pytest.MonkeyPatch, sandbox: Mock) -> None:
    sdk = SimpleNamespace(
        __name__="e2b",
        Sandbox=Mock(),
        CommandExitException=MockCommandExitError,
        TimeoutException=MockTimeoutError,
    )
    sdk.Sandbox.create.return_value = sandbox
    monkeypatch.setattr(backend, "_load_sdk", lambda _: sdk)
    remote = CubeSandbox(api_url="https://cube.example", template="base")
    sdk.Sandbox.create.assert_called_once_with(
        api_url="https://cube.example",
        template="base",
        timeout=300,
        metadata=None,
        lifecycle={"on_timeout": "pause", "auto_resume": True},
    )
    sandbox.commands.run.side_effect = [MockCommandExitError(), MockTimeoutError()]
    assert remote.execute("failed").output == "partial\nfailed"
    timeout = remote.execute("slow", timeout=2)
    assert timeout.exit_code == 124
    assert timeout.output == "Command timed out after 2s"


@pytest.fixture
def managed_sdk(monkeypatch: pytest.MonkeyPatch, sandbox: Mock) -> Mock:
    lock = Lock()

    @contextmanager
    def creation_lock(_dsn: str, _identity: dict[str, str]):
        with lock:
            yield

    sdk = Mock(__name__="cubesandbox", SandboxNotFoundError=MockNotFoundError)
    records = []

    def create(**kwargs: object) -> Mock:
        records.append({"sandboxID": sandbox.sandbox_id, "metadata": kwargs["metadata"]})
        return sandbox

    sdk.Sandbox.create.side_effect = create
    sdk.Sandbox.list_v2.side_effect = lambda **_: list(records)
    sdk.Sandbox.connect.return_value = sandbox
    monkeypatch.setattr(backend, "_load_sdk", lambda _: sdk)
    monkeypatch.setattr(backend, "_creation_lock", creation_lock)
    return sdk


def _open_managed() -> CubeSandbox:
    return CubeSandbox(octop_user="user", octop_agent="agent", lock_dsn="fixture")


def test_concurrent_open_and_reload_reuse_one_sandbox(managed_sdk: Mock, sandbox: Mock) -> None:
    with ThreadPoolExecutor(max_workers=2) as pool:
        one, two = list(pool.map(lambda _: _open_managed(), range(2)))
    assert one.id == two.id
    assert managed_sdk.Sandbox.create.call_count == 1
    assert managed_sdk.Sandbox.create.call_args.kwargs["metadata"] == {
        "octop_user": "user",
        "octop_agent": "agent",
        "octop_scope": "agent",
    }
    one.close()
    sandbox.close.assert_called_once()
    sandbox.kill.assert_not_called()
    assert _open_managed().download_files(["/marker"])[0].content == b"\x89\x00"
    two.destroy()
    sandbox.kill.assert_called_once()


def test_missing_sandbox_is_recreated_and_workspace_restored(managed_sdk: Mock) -> None:
    _open_managed().close()
    managed_sdk.Sandbox.connect.side_effect = MockNotFoundError()
    restore = Mock()
    remote = CubeSandbox(octop_user="user", octop_agent="agent", lock_dsn="fixture", restore_workspace=restore)
    assert managed_sdk.Sandbox.create.call_count == 2
    restore.assert_called_once_with(remote)


def test_connect_errors_do_not_duplicate_sandbox(managed_sdk: Mock) -> None:
    _open_managed().close()
    managed_sdk.Sandbox.connect.side_effect = PermissionError("denied")
    with pytest.raises(PermissionError, match=r"denied"):
        _open_managed()
    assert managed_sdk.Sandbox.create.call_count == 1


def test_reuse_only_never_creates_a_sandbox(managed_sdk: Mock) -> None:
    with pytest.raises(backend.CubeSandboxMissingError, match=r"No CubeSandbox"):
        CubeSandbox(octop_user="user", octop_agent="agent", lock_dsn="fixture", reuse_only=True)
    managed_sdk.Sandbox.create.assert_not_called()


def _postgres_worker(dsn: str, state: Path, barrier: Barrier) -> None:
    sdk = Mock(__name__="cubesandbox")

    def discover(**_kwargs: object) -> list[dict[str, object]]:
        return json.loads(state.read_text(encoding="utf-8")) if state.exists() else []

    def create(**kwargs: object) -> Mock:
        with state.with_suffix(".created").open("a", encoding="utf-8") as log:
            log.write("create\n")
        time.sleep(0.2)
        records = discover()
        records.append({"sandboxID": "cube-test", "metadata": kwargs["metadata"]})
        state.write_text(json.dumps(records), encoding="utf-8")
        created = Mock(sandbox_id="cube-test")
        created.commands.run.return_value = SimpleNamespace(stdout="", stderr="", exit_code=0)
        return created

    sdk.Sandbox.list_v2.side_effect = discover
    sdk.Sandbox.create.side_effect = create
    connected = Mock(sandbox_id="cube-test")
    connected.commands.run.return_value = SimpleNamespace(stdout="", stderr="", exit_code=0)
    sdk.Sandbox.connect.return_value = connected
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(backend, "_load_sdk", lambda _: sdk)
        barrier.wait(timeout=10)
        CubeSandbox(octop_user=state.parent.name, octop_agent="agent", lock_dsn=dsn).close()


@pytest.mark.skipif(not os.environ.get("TEST_POSTGRES_DSN"), reason="requires a disposable Postgres test database")
def test_postgres_lock_serializes_processes(tmp_path: Path) -> None:
    pytest.importorskip("psycopg")
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(2)
    state = tmp_path / "sandboxes.json"
    dsn = os.environ["TEST_POSTGRES_DSN"]
    workers = [ctx.Process(target=_postgres_worker, args=(dsn, state, barrier)) for _ in range(2)]
    try:
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(20)
        assert [worker.exitcode for worker in workers] == [0, 0]
        assert state.with_suffix(".created").read_text(encoding="utf-8").splitlines() == ["create"]
        assert len(json.loads(state.read_text(encoding="utf-8"))) == 1
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join()


def test_execute_guards_compound_commands_on_cd_failure(sandbox: Mock, tmp_path: Path) -> None:
    remote = CubeSandbox(sandbox=sandbox)
    for compound in ("echo one; echo two", "false || echo fallback", "echo bg & wait", "echo a\necho b"):
        remote.execute(compound)
        assert sandbox.commands.run.call_args == call(f"cd -- /workspace || exit $?\n{compound}", timeout=120)

    # Verify the wrapper aborts before executing compound tails when cd fails.
    missing_dir = tmp_path / "does-not-exist"
    marker = tmp_path / "ran.txt"
    script = f"cd -- {missing_dir} || exit $?\nfalse || echo leaked > {marker}; echo also > {marker}"
    proc = subprocess.run(["/bin/sh", "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode != 0
    assert not marker.exists()


def test_map_path_and_to_virtual_path_edge_cases(sandbox: Mock) -> None:
    remote = CubeSandbox(sandbox=sandbox)

    assert remote._map_path(".env") == "/workspace/.env"
    assert remote._map_path("./.env") == "/workspace/.env"
    assert remote._map_path("././.gitignore") == "/workspace/.gitignore"
    assert remote._map_path("/.env") == "/workspace/.env"
    assert remote._map_path(".") == "/workspace"
    assert remote._map_path("./") == "/workspace"
    assert remote._map_path("./.") == "/workspace"
    assert remote._map_path("/") == "/workspace"
    assert remote._map_path("/workspace") == "/workspace"
    assert remote._map_path("/workspace/") == "/workspace"
    assert remote._map_path("/workspace/sub/file.txt") == "/workspace/sub/file.txt"
    assert remote._map_path("/workspace2/file.txt") == "/workspace/workspace2/file.txt"

    for invalid in ("../escape", "/a/../b", "//a", "/a\x00b", "a\\b"):
        with pytest.raises(ValueError, match="Invalid sandbox path"):
            remote._map_path(invalid)

    assert remote._to_virtual_path(".env") == "/.env"
    assert remote._to_virtual_path("./.env") == "/.env"
    assert remote._to_virtual_path("././.gitignore") == "/.gitignore"
    assert remote._to_virtual_path("/workspace/.env") == "/.env"
    assert remote._to_virtual_path("/workspace") == "/"
    assert remote._to_virtual_path("/workspace/") == "/"
    assert remote._to_virtual_path(".") == "/"
    assert remote._to_virtual_path("./") == "/"
    assert remote._to_virtual_path("./.") == "/"
    assert remote._to_virtual_path("") == "/"
    assert remote._to_virtual_path("/workspace/dir/file.txt") == "/dir/file.txt"
    assert remote._to_virtual_path("/etc/hosts") == "/etc/hosts"
    assert remote._to_virtual_path("/workspace2/file.txt") == "/workspace2/file.txt"


def test_rewrite_entry_path_handles_mutable_and_immutable_entries(sandbox: Mock) -> None:
    @dataclasses.dataclass(frozen=True)
    class FrozenEntry:
        path: str
        is_dir: bool = False

    class NamedEntry(NamedTuple):
        path: str
        line: int

    class ReadOnlyEntry:
        @property
        def path(self) -> str:
            return "/workspace/.env"

    remote = CubeSandbox(sandbox=sandbox)

    assert remote._rewrite_entry_path({"path": "/workspace/.env", "is_dir": False}) == {
        "path": "/.env",
        "is_dir": False,
    }
    ns = SimpleNamespace(path="/workspace/sub/a.txt", is_dir=False)
    rewritten_ns = remote._rewrite_entry_path(ns)
    assert rewritten_ns is ns
    assert rewritten_ns.path == "/sub/a.txt"

    frozen = FrozenEntry(path="/workspace/.gitignore", is_dir=False)
    assert remote._rewrite_entry_path(frozen) == FrozenEntry(path="/.gitignore", is_dir=False)

    named = NamedEntry(path="/workspace/src/main.py", line=3)
    assert remote._rewrite_entry_path(named) == NamedEntry(path="/src/main.py", line=3)

    with pytest.raises(AttributeError):
        remote._rewrite_entry_path(ReadOnlyEntry())


@pytest.mark.asyncio
async def test_ls_glob_grep_and_async_wrappers_rewrite_paths(sandbox: Mock) -> None:
    remote = CubeSandbox(sandbox=sandbox)

    # ls / als
    sandbox.commands.run.return_value = SimpleNamespace(
        stdout='{"path": "/workspace/.env", "is_dir": false}\n{"path": "/workspace/sub", "is_dir": true}\n',
        stderr="",
        exit_code=0,
    )
    ls_res = remote.ls("/")
    assert ls_res.error is None
    assert ls_res.entries == [{"path": "/.env", "is_dir": False}, {"path": "/sub", "is_dir": True}]
    assert "cd -- /workspace || exit $?\n" in sandbox.commands.run.call_args.args[0]

    als_res = await remote.als("/sub")
    assert als_res.entries == [{"path": "/.env", "is_dir": False}, {"path": "/sub", "is_dir": True}]

    sandbox.commands.run.return_value = SimpleNamespace(
        stdout='{"error": "not_found"}\n',
        stderr="",
        exit_code=0,
    )
    ls_err = remote.ls("/missing")
    assert ls_err.entries is None
    assert ls_err.error is not None

    # glob / aglob (including truncated metadata preservation)
    sandbox.commands.run.return_value = SimpleNamespace(
        stdout=(
            '{"path": ".env", "is_dir": false}\n{"path": "src/app.py", "is_dir": false}\n{"warning": "time_limit"}\n'
        ),
        stderr="",
        exit_code=0,
    )
    glob_res = remote.glob("*", "/")
    assert glob_res.error is None
    assert glob_res.matches == [{"path": "/.env", "is_dir": False}, {"path": "/src/app.py", "is_dir": False}]
    assert glob_res.truncated is True
    assert glob_res.truncation_reason == "budget"

    aglob_res = await remote.aglob("*.py", "/src")
    assert aglob_res.matches == [{"path": "/src/.env", "is_dir": False}, {"path": "/src/src/app.py", "is_dir": False}]

    sandbox.commands.run.return_value = SimpleNamespace(
        stdout='{"error": "permission_denied"}\n',
        stderr="",
        exit_code=0,
    )
    glob_err = remote.glob("*", "/secret")
    assert glob_err.matches is None
    assert glob_err.error is not None

    # grep / agrep
    sandbox.commands.run.return_value = SimpleNamespace(
        stdout="/workspace/.env\x001:KEY=VAL\n/workspace/src/app.py\x004:KEY = 1\n",
        stderr="",
        exit_code=0,
    )
    grep_res = remote.grep("KEY", max_count=1)
    assert grep_res.error is None
    assert grep_res.truncated is True
    assert grep_res.matches == [{"path": "/.env", "line": 1, "text": "KEY=VAL"}]
    assert "/workspace" in sandbox.commands.run.call_args.args[0]

    agrep_res = await remote.agrep("KEY", path="/src")
    assert agrep_res.error is None
    assert agrep_res.truncated is False
    assert agrep_res.matches == [
        {"path": "/.env", "line": 1, "text": "KEY=VAL"},
        {"path": "/src/app.py", "line": 4, "text": "KEY = 1"},
    ]
    assert "/workspace/src" in sandbox.commands.run.call_args.args[0]

    sandbox.commands.run.return_value = SimpleNamespace(stdout="", stderr="No such file or directory", exit_code=2)
    grep_err = remote.grep("KEY", path="/missing")
    assert grep_err.matches is None
    assert grep_err.error is not None


@pytest.mark.asyncio
async def test_delete_and_adelete_map_workspace_paths(sandbox: Mock) -> None:
    remote = CubeSandbox(sandbox=sandbox)
    sandbox.commands.run.return_value = SimpleNamespace(stdout="", stderr="", exit_code=0)

    del_res = remote.delete("/.env")
    assert del_res.error is None
    assert del_res.path == "/workspace/.env"
    assert sandbox.commands.run.call_args_list[-2:] == [
        call("cd -- /workspace || exit $?\ntest -e /workspace/.env || test -L /workspace/.env", timeout=120),
        call("cd -- /workspace || exit $?\nrm -rf /workspace/.env", timeout=120),
    ]

    adel_res = await remote.adelete("./notes/a.txt")
    assert adel_res.error is None
    assert adel_res.path == "/workspace/notes/a.txt"
    assert sandbox.commands.run.call_args_list[-2:] == [
        call(
            "cd -- /workspace || exit $?\ntest -e /workspace/notes/a.txt || test -L /workspace/notes/a.txt",
            timeout=120,
        ),
        call("cd -- /workspace || exit $?\nrm -rf /workspace/notes/a.txt", timeout=120),
    ]


def test_stat_and_bounded_reads_map_workspace_paths(sandbox: Mock) -> None:
    remote = CubeSandbox(sandbox=sandbox)
    expected_b64 = base64.b64encode(b"/workspace/inbound/note.txt").decode("ascii")

    sandbox.commands.run.return_value = SimpleNamespace(
        stdout=json.dumps({"size": 5, "is_dir": False, "mtime": 1.0}),
        stderr="",
        exit_code=0,
    )
    assert remote.stat_file("/inbound/note.txt") == {"size": 5, "is_dir": False, "mtime": 1.0}
    assert expected_b64 in sandbox.commands.run.call_args.args[0]

    payload_b64 = base64.b64encode(b"hello").decode("ascii")
    sandbox.commands.run.return_value = SimpleNamespace(
        stdout=json.dumps({"b64": payload_b64, "eof": True, "size": 5}),
        stderr="",
        exit_code=0,
    )
    assert remote.read_bytes_range("./inbound/note.txt", max_bytes=16) == b"hello"
    assert expected_b64 in sandbox.commands.run.call_args.args[0]
    assert remote.read_text_bounded("/inbound/note.txt", limit=100) == "hello"
    assert expected_b64 in sandbox.commands.run.call_args.args[0]

    assert remote.stat_file("../escape") is None
    assert remote.read_bytes_range("../escape", max_bytes=16) is None
    assert remote.read_text_bounded("../escape") is None


@pytest.mark.asyncio
async def test_aexecute_e2b_sdk_cancels_background_handle() -> None:
    import asyncio
    import threading

    started = threading.Event()
    gate = threading.Event()

    class _Handle:
        pid = 4242

        def __init__(self) -> None:
            self.killed = False

        def wait(self) -> SimpleNamespace:
            started.set()
            gate.wait(timeout=5.0)
            if self.killed:
                raise MockCommandExitError()
            return SimpleNamespace(stdout="done", stderr="", exit_code=0)

        def kill(self) -> bool:
            self.killed = True
            gate.set()
            return True

    holder: list[_Handle] = []

    class _Cmds:
        def run(self, command: str, *, background: bool = False, timeout: int | None = None) -> Any:
            if "mkdir -p" in command:
                return SimpleNamespace(stdout="", stderr="", exit_code=0)
            assert background is True
            h = _Handle()
            holder.append(h)
            return h

    sb = SimpleNamespace(sandbox_id="cube-e2b", commands=_Cmds(), files=Mock(), kill=Mock(), close=Mock())
    remote = CubeSandbox(sandbox=sb)
    remote._sdk = SimpleNamespace(
        __name__="e2b",
        CommandExitException=MockCommandExitError,
        TimeoutException=MockTimeoutError,
    )

    task = asyncio.create_task(remote.aexecute("sleep 45"))
    await asyncio.to_thread(started.wait, 2.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=2.0)

    assert len(holder) == 1
    assert holder[0].killed is True


@pytest.mark.asyncio
async def test_aexecute_native_cubesandbox_sends_sigkill_on_cancel() -> None:
    import asyncio
    import struct
    import threading

    from cubesandbox import _commands as cc

    started = threading.Event()
    closed = threading.Event()
    posts: list[tuple[str, dict[str, Any]]] = []
    descendant_cmds: list[str] = []

    def _envelope(payload: dict[str, Any]) -> bytes:
        raw = json.dumps(payload).encode("utf-8")
        return bytes([0]) + struct.pack(">I", len(raw)) + raw

    class _FakeResp:
        status_code = 200

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_a: Any) -> None:
            self.close()

        def close(self) -> None:
            closed.set()

        def iter_raw(self):
            yield _envelope({"event": {"start": {"pid": 777}}})
            started.set()
            closed.wait(timeout=5.0)

    class _FakeClient:
        def stream(self, method: str, url: str, **_kw: Any) -> _FakeResp:
            assert method == "POST"
            assert url.endswith("/process.Process/Start")
            return _FakeResp()

        def post(self, url: str, *, json: dict[str, Any], headers: dict[str, str], timeout: float) -> Any:
            posts.append((url, json))
            return SimpleNamespace(status_code=200)

    class _NativeCommands:
        def run(self, command: str, *, timeout: int | None = None) -> SimpleNamespace:
            if "mkdir -p" not in command:
                descendant_cmds.append(command)
            return SimpleNamespace(stdout="", stderr="", exit_code=0)

    native_sb = SimpleNamespace(
        sandbox_id="cube-native",
        commands=_NativeCommands(),
        files=Mock(),
        kill=Mock(),
        close=Mock(),
        _client=_FakeClient(),
        _data={"envdAccessToken": "tok-native"},
        get_host=lambda port: f"127.0.0.1:{port}",
    )
    remote = CubeSandbox(sandbox=native_sb)
    remote._sdk = SimpleNamespace(__name__="cubesandbox")

    task = asyncio.create_task(remote.aexecute("sleep 45"))
    await asyncio.to_thread(started.wait, 2.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=2.0)

    assert closed.is_set()
    assert any("777" in cmd for cmd in descendant_cmds)
    assert posts == [
        (
            f"http://127.0.0.1:{cc.ENVD_PORT}/process.Process/SendSignal",
            {"process": {"pid": 777}, "signal": "SIGNAL_SIGKILL"},
        )
    ]
