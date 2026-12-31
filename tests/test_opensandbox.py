"""Tests for the OpenSandbox backend (mocked SDK — no live server)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from octop_harness.backends import resolve_backend, spec_supports_execution


def _msg(text: str) -> SimpleNamespace:
    return SimpleNamespace(text=text)


def _execution(*, stdout: str = "ok", stderr: str = "", exit_code: int = 0) -> SimpleNamespace:
    return SimpleNamespace(
        logs=SimpleNamespace(
            stdout=[_msg(stdout)] if stdout else [],
            stderr=[_msg(stderr)] if stderr else [],
        ),
        exit_code=exit_code,
    )


@pytest.fixture
def mock_opensandbox() -> Any:
    sandbox = MagicMock()
    sandbox.id = "osb-test-id"
    sandbox.commands.run.return_value = _execution()
    sandbox.files.write_files.return_value = None
    sandbox.files.read_bytes.return_value = b"hello"
    sandbox.destroy.return_value = None

    conn_cls = MagicMock()
    sandbox_sync = MagicMock()
    sandbox_sync.create.return_value = sandbox
    sandbox_sync.connect.return_value = sandbox

    write_entry = MagicMock()
    run_opts = MagicMock()

    modules = {
        "opensandbox": MagicMock(SandboxSync=sandbox_sync),
        "opensandbox.config.connection_sync": MagicMock(ConnectionConfigSync=conn_cls),
        "opensandbox.models.filesystem": MagicMock(WriteEntry=write_entry),
        "opensandbox.models.execd": MagicMock(RunCommandOpts=run_opts),
    }
    with patch.dict("sys.modules", modules):
        yield sandbox_sync, sandbox, conn_cls


class TestSpecSupportsExecution:
    def test_opensandbox_string(self) -> None:
        assert spec_supports_execution("opensandbox") is True

    def test_opensandbox_dict(self) -> None:
        assert spec_supports_execution({"type": "opensandbox", "image": "python:3.12"}) is True


class TestMissingDependency:
    def test_import_error_mentions_extra(self) -> None:
        import builtins

        real_import = builtins.__import__

        def _fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "opensandbox" or name.startswith("opensandbox."):
                raise ImportError("No module named opensandbox")
            return real_import(name, *args, **kwargs)

        with (
            patch("builtins.__import__", side_effect=_fake_import),
            pytest.raises(ImportError, match=r"octop-harness\[opensandbox\]"),
        ):
            resolve_backend({"type": "opensandbox", "domain": "localhost:8080"})


class TestLifecycle:
    def test_resolve_creates_and_close_destroys(self, mock_opensandbox: Any) -> None:
        sandbox_sync, sandbox, conn_cls = mock_opensandbox
        backend = resolve_backend(
            {
                "type": "opensandbox",
                "image": "python:3.12",
                "api_key": "k",
                "domain": "localhost:8080",
                "protocol": "http",
            }
        )
        sandbox_sync.create.assert_called_once()
        conn_cls.assert_called_once()
        result = backend.execute("echo hi")
        assert result.exit_code == 0
        assert "ok" in result.output
        backend.close()
        sandbox.destroy.assert_called_once()
        backend.close()
        assert sandbox.destroy.call_count == 1

    def test_persistent_reconnects_by_id_and_keeps_on_close(self, mock_opensandbox: Any) -> None:
        sandbox_sync, sandbox, _conn = mock_opensandbox
        backend = resolve_backend(
            {
                "type": "opensandbox",
                "image": "python:3.12",
                "domain": "localhost:8080",
                "lifecycle": "persistent",
                "sandbox_id": "osb-test-id",
            }
        )
        sandbox_sync.connect.assert_called_once()
        sandbox_sync.create.assert_not_called()
        assert backend.id == "osb-test-id"
        backend.close()
        sandbox.destroy.assert_not_called()
        backend.destroy()
        sandbox.destroy.assert_called_once()

    def test_upload_and_download(self, mock_opensandbox: Any) -> None:
        _sync, sandbox, _conn = mock_opensandbox
        backend = resolve_backend({"type": "opensandbox", "domain": "127.0.0.1:8080"})
        uploaded = backend.upload_files([("/tmp/a.txt", b"abc")])
        assert uploaded[0].error is None
        sandbox.files.write_files.assert_called_once()
        downloaded = backend.download_files(["/tmp/a.txt"])
        assert downloaded[0].content == b"hello"
        rejected = backend.upload_files([("relative.txt", b"x")])
        assert rejected[0].error is not None

    def test_mkdir_path_quotes_the_path(self, mock_opensandbox: Any) -> None:
        _sync, sandbox, _conn = mock_opensandbox
        backend = resolve_backend({"type": "opensandbox", "domain": "127.0.0.1:8080"})
        backend.mkdir_path("/workspace/a b;rm -rf /")
        command = sandbox.commands.run.call_args.args[0]
        assert command == "mkdir -p '/workspace/a b;rm -rf /'"

    def test_mkdir_path_nonzero_exit_raises(self, mock_opensandbox: Any) -> None:
        _sync, sandbox, _conn = mock_opensandbox
        sandbox.commands.run.return_value = _execution(stdout="denied", exit_code=1)
        backend = resolve_backend({"type": "opensandbox", "domain": "127.0.0.1:8080"})
        with pytest.raises(OSError, match="denied"):
            backend.mkdir_path("/workspace/skills")

    def test_delete_path_quotes_the_path(self, mock_opensandbox: Any) -> None:
        _sync, sandbox, _conn = mock_opensandbox
        backend = resolve_backend({"type": "opensandbox", "domain": "127.0.0.1:8080"})
        backend.delete_path("/skills/a b;rm -rf /")
        command = sandbox.commands.run.call_args.args[0]
        assert command == "rm -rf '/skills/a b;rm -rf /'"

    def test_delete_path_nonzero_exit_raises(self, mock_opensandbox: Any) -> None:
        _sync, sandbox, _conn = mock_opensandbox
        sandbox.commands.run.return_value = _execution(stdout="busy", exit_code=1)
        backend = resolve_backend({"type": "opensandbox", "domain": "127.0.0.1:8080"})
        with pytest.raises(OSError, match="busy"):
            backend.delete_path("/skills/demo")

    def test_move_path_creates_parent_and_quotes(self, mock_opensandbox: Any) -> None:
        _sync, sandbox, _conn = mock_opensandbox
        backend = resolve_backend({"type": "opensandbox", "domain": "127.0.0.1:8080"})
        backend.move_path("/old;rm", "/new name/file;x")
        command = sandbox.commands.run.call_args.args[0]
        assert command == "mkdir -p '/new name' && mv '/old;rm' '/new name/file;x'"

    def test_move_path_nonzero_exit_raises(self, mock_opensandbox: Any) -> None:
        _sync, sandbox, _conn = mock_opensandbox
        sandbox.commands.run.return_value = _execution(stdout="missing", exit_code=1)
        backend = resolve_backend({"type": "opensandbox", "domain": "127.0.0.1:8080"})
        with pytest.raises(OSError, match="missing"):
            backend.move_path("/skills/old", "/skills/new")

    def test_user_scope_isolates_each_expert_workspace(self, mock_opensandbox: Any) -> None:
        _sync, sandbox, _conn = mock_opensandbox
        first = resolve_backend(
            {
                "type": "opensandbox",
                "domain": "127.0.0.1:8080",
                "octop_scope": "user",
                "octop_agent": "AGT1",
            },
            workspace_dir="/home/octop/agents/AGT1",
        )
        second = resolve_backend(
            {
                "type": "opensandbox",
                "domain": "127.0.0.1:8080",
                "octop_scope": "user",
                "octop_agent": "AGT2",
            },
            workspace_dir="/home/octop/agents/AGT2",
        )
        assert first.sandbox_workspace_dir == "/home/octop/agents/AGT1"
        assert second.sandbox_workspace_dir == "/home/octop/agents/AGT2"
        mkdir_cmds = [call.args[0] for call in sandbox.commands.run.call_args_list]
        assert "mkdir -p -- /home/octop/agents/AGT1" in mkdir_cmds
        assert "mkdir -p -- /home/octop/agents/AGT2" in mkdir_cmds
        first.upload_files([("/SOUL.md", b"one")])
        from opensandbox.models.filesystem import WriteEntry

        WriteEntry.assert_any_call(path="/home/octop/agents/AGT1/SOUL.md", data=b"one", mode=0o644)
        first.mkdir_path("/skills")
        command = sandbox.commands.run.call_args.args[0]
        assert command.startswith("cd -- /home/octop/agents/AGT1 || exit $?\n")
        assert "/home/octop/agents/AGT1/skills" in command
