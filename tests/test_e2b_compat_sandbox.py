"""Tests for the E2B SDK-compatible remote sandbox backend."""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass
from typing import Any

import pytest

from octop_harness.backends import e2b_compat_sandbox, resolve_backend, spec_supports_execution
from octop_harness.backends.e2b_compat_sandbox import (
    E2BCompatSandbox,
    E2BCompatSandboxMissingError,
    destroy_e2b_compat_sandbox,
    e2b_compat_spec_lifecycle,
    e2b_compat_spec_scope,
)


class _FakeTimeoutError(Exception):
    pass


class _FakeCommandExitError(Exception):
    def __init__(self, exit_code: int, stdout: str = "", stderr: str = "") -> None:
        super().__init__(stderr or stdout)
        self.exit_code = exit_code
        self.stdout = stdout
        self.stderr = stderr


class _FakeNotFoundError(Exception):
    pass


class _FakeSandboxNotFoundError(_FakeNotFoundError):
    pass


class _FakeFileNotFoundError(_FakeNotFoundError):
    pass


class _FakeAuthError(Exception):
    pass


class _FakeSandboxNotRunningError(_FakeTimeoutError):
    pass


class _FakeSandboxError(Exception):
    def __init__(self, message: str = "", *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class _FakeSandboxUnreachableError(_FakeTimeoutError):
    pass


@dataclass
class _FakeCmdResult:
    exit_code: int
    stdout: str = ""
    stderr: str = ""


class _FakeFiles:
    def __init__(self, owner: _FakeRemoteSandbox | None = None) -> None:
        self.data: dict[str, bytes] = {}
        self._owner = owner

    def write(self, path: str, content: bytes | str) -> None:
        if self._owner is not None and self._owner.next_file_error is not None:
            err = self._owner.next_file_error
            self._owner.next_file_error = None
            raise err
        self.data[path] = content.encode() if isinstance(content, str) else bytes(content)

    def read(self, path: str, format: str = "bytes") -> bytes:
        if self._owner is not None and self._owner.next_file_error is not None:
            err = self._owner.next_file_error
            self._owner.next_file_error = None
            raise err
        if path not in self.data:
            raise _FakeFileNotFoundError(f"no such file: {path}")
        return self.data[path]


class _FakeCommands:
    def __init__(self, owner: _FakeRemoteSandbox) -> None:
        self._owner = owner

    def run(self, command: str, *, timeout: int | None = None) -> _FakeCmdResult:
        self._owner.commands_run.append((command, timeout))
        if self._owner.next_command_error is not None:
            err = self._owner.next_command_error
            self._owner.next_command_error = None
            raise err
        return _FakeCmdResult(exit_code=0, stdout=self._owner.next_stdout)


class _FakeRemoteSandbox:
    def __init__(self, sandbox_id: str, metadata: dict[str, str] | None = None, token: str = "tok-1") -> None:
        self.sandbox_id = sandbox_id
        self.metadata = metadata or {}
        self.token = token
        self.files = _FakeFiles(self)
        self.commands = _FakeCommands(self)
        self.commands_run: list[tuple[str, int | None]] = []
        self.next_stdout = ""
        self.next_command_error: Exception | None = None
        self.next_file_error: Exception | None = None
        self.killed = False
        self.closed = False

    def kill(self) -> None:
        self.killed = True

    def close(self) -> None:
        self.closed = True


class _FakePager:
    def __init__(self, items: list[_FakeRemoteSandbox]) -> None:
        self._items = items
        self._done = False

    @property
    def has_next(self) -> bool:
        return not self._done

    def next_items(self) -> list[_FakeRemoteSandbox]:
        self._done = True
        return self._items


def _install_fake_e2b(
    monkeypatch: pytest.MonkeyPatch,
    *,
    reject_lifecycle_kwarg: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, _FakeRemoteSandbox]]:
    created_calls: list[dict[str, Any]] = []
    registry: dict[str, _FakeRemoteSandbox] = {}
    counter = {"n": 0}

    class _SandboxQuery:
        def __init__(self, *, metadata: dict[str, str] | None = None) -> None:
            self.metadata = metadata or {}

    class _Sandbox:
        @staticmethod
        def create(**kwargs: Any) -> _FakeRemoteSandbox:
            if reject_lifecycle_kwarg and "lifecycle" in kwargs:
                raise TypeError("unexpected keyword argument 'lifecycle'")
            created_calls.append(dict(kwargs))
            counter["n"] += 1
            sid = f"sbx-{counter['n']}"
            remote = _FakeRemoteSandbox(sid, metadata=dict(kwargs.get("metadata") or {}))
            registry[sid] = remote
            return remote

        @staticmethod
        def list(*, query: Any = None, **kwargs: Any) -> _FakePager:
            wanted = getattr(query, "metadata", {}) or {}
            matches = [
                sb
                for sb in registry.values()
                if not sb.killed and all(sb.metadata.get(k) == v for k, v in wanted.items())
            ]
            return _FakePager(matches)

        @staticmethod
        def connect(sandbox_id: str, **kwargs: Any) -> _FakeRemoteSandbox:
            sb = registry.get(sandbox_id)
            if sb is None or sb.killed:
                raise _FakeNotFoundError(sandbox_id)
            return sb

    mod = types.ModuleType("e2b")
    mod.Sandbox = _Sandbox  # type: ignore[attr-defined]
    mod.SandboxQuery = _SandboxQuery  # type: ignore[attr-defined]
    mod.TimeoutException = _FakeTimeoutError  # type: ignore[attr-defined]
    mod.CommandExitException = _FakeCommandExitError  # type: ignore[attr-defined]
    mod.NotFoundException = _FakeNotFoundError  # type: ignore[attr-defined]
    mod.SandboxNotFoundException = _FakeSandboxNotFoundError  # type: ignore[attr-defined]
    mod.FileNotFoundException = _FakeFileNotFoundError  # type: ignore[attr-defined]
    mod.AuthenticationException = _FakeAuthError  # type: ignore[attr-defined]
    mod.SandboxNotRunningException = _FakeSandboxNotRunningError  # type: ignore[attr-defined]
    mod.SandboxException = _FakeSandboxError  # type: ignore[attr-defined]
    mod.SandboxUnreachableException = _FakeSandboxUnreachableError  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "e2b", mod)
    monkeypatch.setattr(e2b_compat_sandbox, "e2b", mod)
    return created_calls, registry


def test_ephemeral_lifecycle_per_instance_connection_and_close_destroys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_calls, registry = _install_fake_e2b(monkeypatch)

    sbx = E2BCompatSandbox(
        template="tpl-a",
        api_url="https://api-a.internal",
        api_key="key-a",
        domain="sbx-a.internal",
        headers={"X-Tenant": "team-a"},
        timeout=180,
        command_timeout=45,
        lifecycle="ephemeral",
    )
    assert sbx.id == "sbx-1"
    assert sbx.lifecycle == "ephemeral"
    assert created_calls == [
        {
            "template": "tpl-a",
            "api_url": "https://api-a.internal",
            "api_key": "key-a",
            "domain": "sbx-a.internal",
            "headers": {"X-Tenant": "team-a"},
            "timeout": 180,
        }
    ]

    remote = registry["sbx-1"]
    uploaded = sbx.upload_files([("/notes/hello.txt", b"world")])
    assert uploaded[0].error is None
    assert "/workspace/notes/hello.txt" in remote.files.data

    downloaded = sbx.download_files(["/notes/hello.txt"])
    assert downloaded[0].error is None
    assert downloaded[0].content == b"world"

    remote.next_stdout = "ok"
    res = sbx.execute("echo ok")
    assert res.exit_code == 0
    assert res.output == "ok"
    assert remote.commands_run[-1][0].startswith("cd -- /workspace || exit $?\necho ok")
    assert remote.commands_run[-1][1] == 45

    remote.next_command_error = _FakeTimeoutError("slow")
    timeout_res = sbx.execute("sleep 99", timeout=3)
    assert timeout_res.exit_code == 124
    assert "3s" in timeout_res.output

    sbx.close()
    assert remote.killed is True
    assert remote.closed is True


def test_persistent_lifecycle_reconnects_isolates_named_instances_and_keeps_on_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_calls, registry = _install_fake_e2b(monkeypatch)

    first = E2BCompatSandbox(
        template="base",
        api_url="https://shared.internal",
        api_key="key-1",
        lifecycle="persistent",
        octop_backend="vendor-a",
        octop_user="42",
        octop_agent="AGT1",
        octop_scope="agent",
    )
    assert first.id == "sbx-1"
    remote_a = registry["sbx-1"]
    first.close()
    assert remote_a.killed is False
    assert remote_a.closed is True

    reconnected = E2BCompatSandbox(
        template="base",
        api_url="https://shared.internal",
        api_key="key-1",
        lifecycle="persistent",
        octop_backend="vendor-a",
        octop_user="42",
        octop_agent="AGT1",
        octop_scope="agent",
    )
    assert reconnected.id == "sbx-1"
    assert len(created_calls) == 1

    second = E2BCompatSandbox(
        template="base",
        api_url="https://shared.internal",
        api_key="key-1",
        lifecycle="persistent",
        octop_backend="vendor-b",
        octop_user="42",
        octop_agent="AGT1",
        octop_scope="agent",
    )
    assert second.id == "sbx-2"
    assert len(created_calls) == 2

    reconnected.destroy()
    assert remote_a.killed is True

    with pytest.raises(E2BCompatSandboxMissingError):
        E2BCompatSandbox(
            template="base",
            api_url="https://shared.internal",
            api_key="key-1",
            lifecycle="persistent",
            octop_backend="vendor-a",
            octop_user="42",
            octop_agent="AGT1",
            octop_scope="agent",
            reuse_only=True,
        )


def test_persistent_user_scope_shares_across_agents_and_auto_pause_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_calls, _registry = _install_fake_e2b(monkeypatch, reject_lifecycle_kwarg=True)

    a1 = E2BCompatSandbox(
        api_url="https://shared.internal",
        api_key="key-1",
        lifecycle="persistent",
        auto_pause=True,
        octop_backend="shared-user-box",
        octop_user="7",
        octop_agent="AGT_1",
        octop_scope="user",
    )
    a2 = E2BCompatSandbox(
        api_url="https://shared.internal",
        api_key="key-1",
        lifecycle="persistent",
        auto_pause=True,
        octop_backend="shared-user-box",
        octop_user="7",
        octop_agent="AGT_2",
        octop_scope="user",
    )
    assert a1.id == a2.id == "sbx-1"
    assert len(created_calls) == 1


def test_resolve_backend_instantiates_e2b_compat_from_env_and_ignores_spec_conn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_calls, _registry = _install_fake_e2b(monkeypatch)
    monkeypatch.setenv("E2B_API_URL", "https://env-api.internal")
    monkeypatch.setenv("E2B_API_KEY", "env-key")
    monkeypatch.setenv("E2B_DOMAIN", "env-sbx.internal")

    assert spec_supports_execution("e2b_compat") is True
    assert spec_supports_execution({"type": "e2b_compat"}) is True

    direct = resolve_backend(
        {
            "type": "e2b_compat",
            "api_url": "https://untrusted-spec.internal",
            "api_key": "untrusted-key",
            "domain": "untrusted-domain.internal",
            "headers": {"X-Untrusted": "1"},
            "lock_dsn": "postgresql://untrusted",
            "template": "tpl-1",
        },
        _scope_host_artifacts=False,
    )
    assert isinstance(direct, E2BCompatSandbox)
    assert created_calls[0] == {
        "template": "tpl-1",
        "api_url": "https://env-api.internal",
        "api_key": "env-key",
        "domain": "env-sbx.internal",
        "timeout": 300,
    }
    direct.close()


def test_persistent_uses_pg_advisory_lock_when_lock_dsn_env_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_e2b(monkeypatch)
    monkeypatch.setenv("E2B_API_URL", "https://env-api.internal")
    monkeypatch.setenv("E2B_API_KEY", "env-key")
    monkeypatch.setenv("OCTOP_E2B_COMPAT_LOCK_DSN", "postgresql://octop:pass@pg:5432/octop")

    executed: list[tuple[str, Any]] = []
    connected_dsns: list[tuple[str, Any]] = []

    class _FakeConn:
        def __enter__(self) -> _FakeConn:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def execute(self, sql: str, params: Any = None) -> None:
            executed.append((sql, params))

    fake_psycopg = types.ModuleType("psycopg")
    fake_psycopg.connect = lambda dsn, **kwargs: (  # type: ignore[attr-defined]
        connected_dsns.append((dsn, kwargs)) or _FakeConn()
    )
    monkeypatch.setitem(sys.modules, "psycopg", fake_psycopg)

    sbx = E2BCompatSandbox(
        template="tpl-pg",
        lifecycle="persistent",
        octop_backend="e2b-pg",
        octop_user="7",
        octop_agent="AGT_PG",
        octop_scope="agent",
    )
    assert sbx.id == "sbx-1"
    assert connected_dsns == [("postgresql://octop:pass@pg:5432/octop", {"connect_timeout": 10})]
    assert executed[0] == ("SET LOCAL lock_timeout = '60s'", None)
    assert executed[1][0] == "SELECT pg_advisory_xact_lock(%s)"
    assert isinstance(executed[1][1][0], int)
    sbx.close()


def test_spec_lifecycle_and_scope_normalization() -> None:
    assert e2b_compat_spec_lifecycle({}) == "ephemeral"
    assert e2b_compat_spec_lifecycle({"lifecycle": "PERSISTENT"}) == "persistent"
    assert e2b_compat_spec_lifecycle({"lifecycle": "other"}) == "ephemeral"

    assert e2b_compat_spec_scope({}) == "agent"
    assert e2b_compat_spec_scope({"sandbox_scope": "user"}) == "user"
    assert e2b_compat_spec_scope({"octop_scope": "USER"}) == "user"
    assert e2b_compat_spec_scope({"sandbox_scope": "fixed", "octop_scope": "user"}) == "user"
    assert e2b_compat_spec_scope({"sandbox_scope": "fixed"}) == "agent"


def test_destroy_e2b_compat_sandbox_reuses_or_ignores_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_e2b(monkeypatch)
    monkeypatch.setenv("E2B_API_URL", "https://env-api.internal")
    monkeypatch.setenv("E2B_API_KEY", "env-key")

    spec = {
        "type": "e2b_compat",
        "lifecycle": "persistent",
        "octop_user": "7",
        "octop_agent": "AGT_DESTROY",
        "octop_scope": "agent",
    }
    assert destroy_e2b_compat_sandbox(spec) is False

    sbx = E2BCompatSandbox(
        lifecycle="persistent",
        octop_user="7",
        octop_agent="AGT_DESTROY",
        octop_scope="agent",
    )
    sbx.close()
    assert destroy_e2b_compat_sandbox(spec) is True
    assert destroy_e2b_compat_sandbox(spec) is False


def test_persistent_reconnects_on_sdk_errors_and_passes_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _created_calls, registry = _install_fake_e2b(monkeypatch)
    connect_calls: list[tuple[str, dict[str, Any]]] = []

    def _connect_fresh(sandbox_id: str, **kwargs: Any) -> _FakeRemoteSandbox:
        connect_calls.append((sandbox_id, dict(kwargs)))
        current = registry.get(sandbox_id)
        if current is None or current.killed:
            raise _FakeSandboxNotFoundError(sandbox_id)
        fresh = _FakeRemoteSandbox(
            sandbox_id,
            metadata=dict(current.metadata),
            token=f"tok-{len(connect_calls) + 1}",
        )
        fresh.files.data = dict(current.files.data)
        registry[sandbox_id] = fresh
        return fresh

    monkeypatch.setattr(e2b_compat_sandbox.e2b.Sandbox, "connect", staticmethod(_connect_fresh))

    sbx = E2BCompatSandbox(
        api_url="https://shared.internal",
        api_key="key-1",
        lifecycle="persistent",
        auto_pause=True,
        octop_user="42",
        octop_agent="XHWWHF",
    )
    registry["sbx-1"].files.data["/workspace/.octop/manifest.json"] = b'{"ok": true}'

    for idx, err in enumerate(
        (
            _FakeAuthError("unauthorized"),
            _FakeSandboxNotRunningError("not running"),
            _FakeSandboxUnreachableError("unreachable"),
            _FakeNotFoundError("not found"),
        ),
        start=1,
    ):
        prev = registry["sbx-1"]
        prev.next_command_error = err
        res = sbx.execute(f"echo step-{idx}")
        assert res.exit_code == 0
        assert prev.closed is True
        assert len(connect_calls) == idx
        assert connect_calls[idx - 1] == (
            "sbx-1",
            {"api_url": "https://shared.internal", "api_key": "key-1", "timeout": 300},
        )
        fresh = registry["sbx-1"]
        assert fresh is not prev
        assert fresh.token == f"tok-{idx + 1}"

    registry["sbx-1"].next_file_error = _FakeAuthError("unauthorized")
    dl = sbx.download_files(["/.octop/manifest.json"])
    assert dl[0].error is None
    assert dl[0].content == b'{"ok": true}'
    assert len(connect_calls) == 5

    missing = sbx.download_files(["/does-not-exist.txt"])
    assert missing[0].error is not None
    assert len(connect_calls) == 5

    registry["sbx-1"].next_file_error = _FakeAuthError("unauthorized")
    ul = sbx.upload_files([("/notes/a.txt", b"hello")])
    assert ul[0].error is None
    assert len(connect_calls) == 6
    assert registry["sbx-1"].files.data["/workspace/notes/a.txt"] == b"hello"
    sbx.close()


def test_persistent_concurrent_stale_errors_reconnect_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import concurrent.futures
    import threading

    _created_calls, registry = _install_fake_e2b(monkeypatch)
    connect_calls = 0
    connect_lock = threading.Lock()
    barrier = threading.Barrier(3)

    def _connect_fresh(sandbox_id: str, **kwargs: Any) -> _FakeRemoteSandbox:
        nonlocal connect_calls
        with connect_lock:
            connect_calls += 1
        current = registry[sandbox_id]
        fresh = _FakeRemoteSandbox(sandbox_id, metadata=dict(current.metadata), token="tok-fresh")
        fresh.next_stdout = "ok"
        registry[sandbox_id] = fresh
        return fresh

    monkeypatch.setattr(e2b_compat_sandbox.e2b.Sandbox, "connect", staticmethod(_connect_fresh))

    sbx = E2BCompatSandbox(
        api_url="https://shared.internal",
        api_key="key-1",
        lifecycle="persistent",
        octop_user="42",
        octop_agent="XHWWHF",
    )
    stale = registry["sbx-1"]

    def _always_auth_fail(command: str, *, timeout: int | None = None) -> _FakeCmdResult:
        barrier.wait(timeout=5)
        raise _FakeAuthError("unauthorized")

    stale.commands.run = _always_auth_fail  # type: ignore[method-assign]

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda i: sbx.execute(f"echo {i}"), range(3)))

    assert all(r.exit_code == 0 and r.output == "ok" for r in results)
    assert connect_calls == 1
    sbx.close()


def test_persistent_reconnect_does_not_loop_and_ephemeral_does_not_reconnect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _created_calls, registry = _install_fake_e2b(monkeypatch)
    connect_calls = 0

    def _connect_always_bad(sandbox_id: str, **kwargs: Any) -> _FakeRemoteSandbox:
        nonlocal connect_calls
        connect_calls += 1
        fresh = _FakeRemoteSandbox(sandbox_id, metadata=dict(registry[sandbox_id].metadata), token="tok-bad")
        fresh.next_command_error = _FakeAuthError("still unauthorized")
        registry[sandbox_id] = fresh
        return fresh

    monkeypatch.setattr(e2b_compat_sandbox.e2b.Sandbox, "connect", staticmethod(_connect_always_bad))

    persistent = E2BCompatSandbox(
        api_url="https://shared.internal",
        api_key="key-1",
        lifecycle="persistent",
        octop_user="42",
        octop_agent="BAD_KEY",
    )
    registry["sbx-1"].next_command_error = _FakeAuthError("unauthorized")
    with pytest.raises(_FakeAuthError, match="still unauthorized"):
        persistent.execute("echo hi")
    assert connect_calls == 1
    persistent.close()

    connect_calls = 0
    ephemeral = E2BCompatSandbox(
        api_url="https://shared.internal",
        api_key="key-1",
        lifecycle="ephemeral",
    )
    registry["sbx-2"].next_command_error = _FakeAuthError("unauthorized")
    with pytest.raises(_FakeAuthError, match="unauthorized"):
        ephemeral.execute("echo hi")
    assert connect_calls == 0
    ephemeral.close()


def test_persistent_reconnect_uses_pg_advisory_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import concurrent.futures
    import threading

    _created_calls, registry = _install_fake_e2b(monkeypatch)
    monkeypatch.setenv("E2B_API_URL", "https://env-api.internal")
    monkeypatch.setenv("E2B_API_KEY", "env-key")
    monkeypatch.setenv("OCTOP_E2B_COMPAT_LOCK_DSN", "postgresql://octop:pass@pg:5432/octop")

    lock_keys: list[int] = []
    pg_lock = threading.Lock()
    connect_calls = 0

    class _FakeConn:
        def __enter__(self) -> _FakeConn:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def execute(self, sql: str, params: Any = None) -> None:
            with pg_lock:
                if sql == "SELECT pg_advisory_xact_lock(%s)" and params:
                    lock_keys.append(params[0])

    fake_psycopg = types.ModuleType("psycopg")
    fake_psycopg.connect = lambda _dsn, **_kwargs: _FakeConn()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "psycopg", fake_psycopg)

    def _connect_fresh(sandbox_id: str, **kwargs: Any) -> _FakeRemoteSandbox:
        nonlocal connect_calls
        connect_calls += 1
        fresh = _FakeRemoteSandbox(
            sandbox_id,
            metadata=dict(registry[sandbox_id].metadata),
            token=f"tok-{connect_calls}",
        )
        fresh.next_stdout = "resumed"
        registry[sandbox_id] = fresh
        return fresh

    monkeypatch.setattr(e2b_compat_sandbox.e2b.Sandbox, "connect", staticmethod(_connect_fresh))

    sbx = E2BCompatSandbox(
        lifecycle="persistent",
        octop_backend="e2b-pg",
        octop_user="7",
        octop_agent="AGT_DIST",
        octop_scope="agent",
    )
    assert len(lock_keys) == 1
    creation_key = lock_keys[0]

    barrier = threading.Barrier(3)
    stale = registry["sbx-1"]

    def _always_auth_fail(command: str, *, timeout: int | None = None) -> _FakeCmdResult:
        barrier.wait(timeout=5)
        raise _FakeAuthError("unauthorized")

    stale.commands.run = _always_auth_fail  # type: ignore[method-assign]

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda i: sbx.execute(f"echo {i}"), range(3)))

    assert all(r.exit_code == 0 and r.output == "resumed" for r in results)
    assert connect_calls == 1
    assert len(lock_keys) == 2
    assert lock_keys[1] != creation_key
    sbx.close()


def test_persistent_reconnect_cleans_up_handle_on_concurrent_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import concurrent.futures
    import threading

    _created_calls, registry = _install_fake_e2b(monkeypatch)
    in_connect = threading.Event()
    proceed_connect = threading.Event()
    created_during_close: list[_FakeRemoteSandbox] = []

    def _connect_blocking(sandbox_id: str, **kwargs: Any) -> _FakeRemoteSandbox:
        in_connect.set()
        proceed_connect.wait(timeout=5)
        fresh = _FakeRemoteSandbox(sandbox_id, metadata=dict(registry[sandbox_id].metadata), token="tok-orphan")
        created_during_close.append(fresh)
        return fresh

    monkeypatch.setattr(e2b_compat_sandbox.e2b.Sandbox, "connect", staticmethod(_connect_blocking))

    sbx = E2BCompatSandbox(
        api_url="https://shared.internal",
        api_key="key-1",
        lifecycle="persistent",
        octop_user="7",
        octop_agent="AGT_CLOSE_RACE",
    )
    registry["sbx-1"].next_command_error = _FakeAuthError("unauthorized")

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(sbx.execute, "echo racing-close")
        assert in_connect.wait(timeout=5)
        sbx.close()
        proceed_connect.set()
        with pytest.raises(RuntimeError, match="closed"):
            fut.result(timeout=5)

    assert len(created_during_close) == 1
    assert created_during_close[0].closed is True


def test_persistent_reconnect_retries_on_409_conflict_for_concurrent_burst(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import concurrent.futures
    import threading

    _created_calls, registry = _install_fake_e2b(monkeypatch)
    monkeypatch.setattr(e2b_compat_sandbox, "_CONNECT_RETRY_INITIAL_DELAY_SECONDS", 0.01)
    monkeypatch.setattr(e2b_compat_sandbox, "_CONNECT_RETRY_MAX_DELAY_SECONDS", 0.02)

    attempts = 0
    attempts_lock = threading.Lock()
    barrier = threading.Barrier(3)

    def _connect_after_409(sandbox_id: str, **kwargs: Any) -> _FakeRemoteSandbox:
        nonlocal attempts
        with attempts_lock:
            attempts += 1
            current_attempt = attempts
        if current_attempt <= 2:
            raise _FakeSandboxError("409: conflict", status_code=409)
        fresh = _FakeRemoteSandbox(sandbox_id, metadata=dict(registry[sandbox_id].metadata), token="tok-ready")
        fresh.next_stdout = "ok"
        registry[sandbox_id] = fresh
        return fresh

    monkeypatch.setattr(e2b_compat_sandbox.e2b.Sandbox, "connect", staticmethod(_connect_after_409))

    sbx = E2BCompatSandbox(
        api_url="https://shared.internal",
        api_key="key-1",
        lifecycle="persistent",
        octop_user="42",
        octop_agent="XHWWHF",
    )
    stale = registry["sbx-1"]

    def _fail_unreachable(command: str, *, timeout: int | None = None) -> _FakeCmdResult:
        barrier.wait(timeout=5)
        raise _FakeSandboxUnreachableError("unreachable")

    stale.commands.run = _fail_unreachable  # type: ignore[method-assign]

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda i: sbx.execute(f"echo {i}"), range(3)))

    assert all(r.exit_code == 0 and r.output == "ok" for r in results)
    assert attempts == 3
    sbx.close()


@pytest.mark.asyncio
async def test_aexecute_uses_background_handle_and_handles_exit_timeout_and_reconnect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    _created_calls, registry = _install_fake_e2b(monkeypatch)
    sbx = E2BCompatSandbox(
        api_url="https://shared.internal",
        api_key="key-1",
        lifecycle="persistent",
        octop_user="42",
        octop_agent="XHWWHF",
    )
    remote = registry["sbx-1"]
    calls: list[dict[str, Any]] = []

    class _Handle:
        def __init__(self, pid: int, action: Any) -> None:
            self.pid = pid
            self._action = action
            self.killed = False

        def wait(self) -> _FakeCmdResult:
            return self._action()

        def kill(self) -> bool:
            self.killed = True
            return True

    def _run_bg(command: str, *, background: bool = False, timeout: int | None = None) -> Any:
        calls.append({"command": command, "background": background, "timeout": timeout})
        if "nonzero" in command:
            def _fail_exit() -> _FakeCmdResult:
                raise _FakeCommandExitError(7, stdout="partial", stderr="boom")
            return _Handle(102, _fail_exit)
        if "slow-timeout" in command:
            def _fail_timeout() -> _FakeCmdResult:
                raise _FakeTimeoutError("timed out")
            return _Handle(103, _fail_timeout)
        return _Handle(101, lambda: _FakeCmdResult(exit_code=0, stdout="hello\n", stderr="warn\n"))

    remote.commands.run = _run_bg  # type: ignore[method-assign]

    res = await sbx.aexecute("echo hello")
    assert res.exit_code == 0
    assert res.output == "hello\nwarn"
    assert calls[-1]["background"] is True

    res_err = await sbx.aexecute("nonzero")
    assert res_err.exit_code == 7
    assert res_err.output == "partial\nboom"

    res_to = await sbx.aexecute("slow-timeout", timeout=5)
    assert res_to.exit_code == 124
    assert "5s" in res_to.output

    # Reconnect on start error
    stale = remote
    fresh = _FakeRemoteSandbox("sbx-1", metadata=dict(stale.metadata), token="tok-2")
    fresh.commands.run = lambda cmd, *, background=False, timeout=None: _Handle(  # type: ignore[method-assign]
        201, lambda: _FakeCmdResult(exit_code=0, stdout="reconnected\n")
    )
    monkeypatch.setattr(e2b_compat_sandbox.e2b.Sandbox, "connect", staticmethod(lambda *_a, **_kw: fresh))

    def _fail_start(command: str, *, background: bool = False, timeout: int | None = None) -> Any:
        raise _FakeSandboxUnreachableError("paused")

    stale.commands.run = _fail_start  # type: ignore[method-assign]
    res_rc = await asyncio.wait_for(sbx.aexecute("echo again"), timeout=2.0)
    assert res_rc.exit_code == 0
    assert res_rc.output == "reconnected"
    sbx.close()


@pytest.mark.asyncio
async def test_aexecute_cancel_during_wait_kills_only_cancelled_handle() -> None:
    import asyncio
    import threading

    class _CancelableHandle:
        def __init__(self, pid: int, started: threading.Event, gate: threading.Event, result: str) -> None:
            self.pid = pid
            self._started = started
            self._gate = gate
            self._result = result
            self.killed = False

        def wait(self) -> _FakeCmdResult:
            self._started.set()
            self._gate.wait(timeout=5.0)
            if self.killed:
                raise _FakeCommandExitError(137, stderr="killed")
            return _FakeCmdResult(exit_code=0, stdout=self._result)

        def kill(self) -> bool:
            self.killed = True
            self._gate.set()
            return True

    h1_started, h1_gate = threading.Event(), threading.Event()
    h2_started, h2_gate = threading.Event(), threading.Event()
    handles: dict[str, _CancelableHandle] = {}

    class _BgCommands:
        def run(self, command: str, *, background: bool = False, timeout: int | None = None) -> Any:
            if "mkdir -p" in command:
                return _FakeCmdResult(exit_code=0)
            assert background is True
            if "cmd1" in command:
                h = _CancelableHandle(111, h1_started, h1_gate, "out1")
                handles["cmd1"] = h
                return h
            h = _CancelableHandle(222, h2_started, h2_gate, "out2")
            handles["cmd2"] = h
            return h

    fake = _FakeRemoteSandbox("sbx-bg")
    fake.commands = _BgCommands()  # type: ignore[assignment]
    sbx = E2BCompatSandbox(sandbox=fake)

    t1 = asyncio.create_task(sbx.aexecute("cmd1"))
    t2 = asyncio.create_task(sbx.aexecute("cmd2"))
    await asyncio.to_thread(h1_started.wait, 2.0)
    await asyncio.to_thread(h2_started.wait, 2.0)

    t1.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(t1, timeout=2.0)

    assert handles["cmd1"].killed is True
    assert handles["cmd2"].killed is False

    h2_gate.set()
    res2 = await asyncio.wait_for(t2, timeout=2.0)
    assert res2.exit_code == 0
    assert res2.output == "out2"


@pytest.mark.asyncio
async def test_aexecute_cancel_mid_start_kills_returned_handle() -> None:
    import asyncio
    import threading

    in_start = threading.Event()
    release_start = threading.Event()
    killed_ev = threading.Event()
    created: list[Any] = []

    class _LateHandle:
        pid = 333

        def __init__(self) -> None:
            self.killed = False

        def wait(self) -> _FakeCmdResult:
            return _FakeCmdResult(exit_code=0, stdout="should-not-complete")

        def kill(self) -> bool:
            self.killed = True
            killed_ev.set()
            return True

    class _SlowStartCommands:
        def run(self, command: str, *, background: bool = False, timeout: int | None = None) -> Any:
            if "mkdir -p" in command:
                return _FakeCmdResult(exit_code=0)
            in_start.set()
            release_start.wait(timeout=5.0)
            h = _LateHandle()
            created.append(h)
            return h

    fake = _FakeRemoteSandbox("sbx-late")
    fake.commands = _SlowStartCommands()  # type: ignore[assignment]
    sbx = E2BCompatSandbox(sandbox=fake)

    task = asyncio.create_task(sbx.aexecute("sleep 45"))
    await asyncio.to_thread(in_start.wait, 2.0)
    task.cancel()
    await asyncio.sleep(0.05)
    release_start.set()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=2.0)

    assert len(created) == 1
    assert killed_ev.is_set()
    assert created[0].killed is True


@pytest.mark.asyncio
async def test_aexecute_fallback_when_commands_run_lacks_background() -> None:
    fake = _FakeRemoteSandbox("sbx-min")
    fake.next_stdout = "minimal-ok\n"
    sbx = E2BCompatSandbox(sandbox=fake)

    res = await sbx.aexecute("echo hi")
    assert res.exit_code == 0
    assert res.output == "minimal-ok"

